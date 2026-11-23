"""Offline unit tests for web extraction and the top-level ingest() pipeline."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass

import httpx
import pytest

from ingestion import IngestedSource, IngestionConfig, UnsafeUrlError, ingest


@dataclass
class _Snippet:
    text: str


class _Transcript:
    language_code = "en"
    is_generated = False

    def __init__(self, text: str) -> None:
        self._text = text

    def fetch(self) -> list[_Snippet]:
        return [_Snippet(self._text)]


class _FakeYtApi:
    def __init__(self, text: str) -> None:
        self._text = text

    def list(self, _vid: str) -> list[_Transcript]:
        return [_Transcript(self._text)]


def test_ingest_topic_requires_no_network_and_redacts() -> None:
    src = ingest(
        "gradient descent with token sk-secret-123",
        redact_fn=lambda s: s.replace("sk-secret-123", "[REDACTED]"),
    )
    assert isinstance(src, IngestedSource)
    assert src.kind == "topic"
    assert src.status == "ok"
    assert "[REDACTED]" in src.title
    assert src.full_text == ""
    assert src.excerpt == ""


def test_ingest_web_extract_fast_path_and_fallback(
    public_resolver: Callable[[str], list[str]],
) -> None:
    def ok_dispatch(name: str, args: dict[str, object]) -> str:
        assert name == "web_extract"
        assert args == {"urls": ["https://example.com/post"]}
        return json.dumps(
            {
                "results": [
                    {
                        "url": "https://example.com/post",
                        "title": "Backprop Notes",
                        "content": "Chain rule propagates gradients backward.",
                    }
                ]
            }
        )

    fast = ingest(
        "https://example.com/post focus on chain rule",
        dispatch_tool=ok_dispatch,
        resolver=public_resolver,
    )
    assert fast.status == "ok"
    assert fast.title == "Backprop Notes"
    assert fast.user_focus == "focus on chain rule"
    assert "Chain rule propagates gradients backward." in fast.excerpt

    # Failing/empty web_extract falls back transparently to direct HTTP
    def failing_dispatch(_name: str, _args: dict[str, object]) -> str:
        return json.dumps({"results": [{"error": "provider unconfigured"}]})

    html_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                text="<html><head><title>Fallback Page</title></head><body><article><p>Fallback body text with enough length to pass.</p></article></body></html>",
            )
        )
    )
    fallback = ingest(
        "https://example.com/post",
        dispatch_tool=failing_dispatch,
        http_client=html_client,
        resolver=public_resolver,
    )
    assert fallback.status == "ok"
    assert fallback.title == "Fallback Page"
    assert "Fallback body text" in fallback.excerpt


def test_ingest_web_handles_redirects_binary_http_errors_and_byte_caps(
    public_resolver: Callable[[str], list[str]],
) -> None:
    # Redirect to private IP must raise UnsafeUrlError
    redirect_private_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                302, headers={"location": "http://169.254.169.254/latest/meta-data/"}
            )
        )
    )
    with pytest.raises(UnsafeUrlError):
        ingest(
            "https://example.com/redir",
            http_client=redirect_private_client,
            resolver=public_resolver,
        )

    # Binary PDF returns status="error"
    pdf_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200, headers={"content-type": "application/pdf"}, content=b"%PDF-1.4"
            )
        )
    )
    pdf_src = ingest(
        "https://example.com/paper.pdf", http_client=pdf_client, resolver=public_resolver
    )
    assert pdf_src.status == "error"
    assert "Binary/PDF" in (pdf_src.warning or "")

    # HTTP 404 returns status="error"
    err_client = httpx.Client(transport=httpx.MockTransport(lambda _req: httpx.Response(404)))
    not_found = ingest(
        "https://example.com/missing", http_client=err_client, resolver=public_resolver
    )
    assert not_found.status == "error"
    assert "404" in (not_found.warning or "")

    # Byte cap + inline bounding (<= 8,000 chars)
    oversized_body = "Word " * 12_000  # 60,000 chars
    big_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200, headers={"content-type": "text/plain"}, text=oversized_body
            )
        )
    )
    bounded = ingest(
        "https://example.com/long.txt",
        config=IngestionConfig(max_download_bytes=50_000, max_inline_chars=8_000),
        http_client=big_client,
        resolver=public_resolver,
    )
    assert bounded.status == "ok"
    assert bounded.truncated is True
    assert len(bounded.excerpt) <= 8_000
    assert "middle truncated" in bounded.excerpt

    # Redirect loop exceeding max_redirects and redirect missing Location
    loop_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(302, headers={"location": "https://example.com/loop"})
        )
    )
    loop_src = ingest(
        "https://example.com/loop",
        config=IngestionConfig(max_redirects=2),
        http_client=loop_client,
        resolver=public_resolver,
    )
    assert loop_src.status == "error"
    assert "Exceeded maximum redirects" in (loop_src.warning or "")

    no_loc_client = httpx.Client(transport=httpx.MockTransport(lambda _req: httpx.Response(302)))
    no_loc_src = ingest(
        "https://example.com/noloc", http_client=no_loc_client, resolver=public_resolver
    )
    assert no_loc_src.status == "error"
    assert "missing Location" in (no_loc_src.warning or "")

    # Empty page text returns status="error"
    empty_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200, headers={"content-type": "text/html"}, text="<html><body></body></html>"
            )
        )
    )
    empty_src = ingest(
        "https://example.com/empty", http_client=empty_client, resolver=public_resolver
    )
    assert empty_src.status == "error"
    assert "no readable text" in (empty_src.warning or "")

    # web_extract raising an exception falls back to direct HTTP; transport exception returns status="error"
    def raising_dispatch(_name: str, _args: dict[str, object]) -> str:
        raise RuntimeError("tool crashed")

    def exploding_transport(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    err_transport_client = httpx.Client(transport=httpx.MockTransport(exploding_transport))
    err_src = ingest(
        "https://example.com/down",
        dispatch_tool=raising_dispatch,
        http_client=err_transport_client,
        resolver=public_resolver,
    )
    assert err_src.status == "error"
    assert "Failed to fetch URL" in (err_src.warning or "")


def test_ingest_youtube_end_to_end_with_redaction() -> None:
    oembed_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, json={"title": "LoRA Fine-Tuning"})
        )
    )
    src = ingest(
        "https://youtu.be/dQw4w9WgXcQ focus on rank r",
        transcript_api=_FakeYtApi(
            "Low-rank adaptation freezes base weights with token secret_val."
        ),
        http_client=oembed_client,
        redact_fn=lambda s: s.replace("secret_val", "[REDACTED]"),
    )
    assert src.kind == "youtube"
    assert src.status == "ok"
    assert src.title == "LoRA Fine-Tuning"
    assert src.user_focus == "focus on rank r"
    assert "[REDACTED]" in src.excerpt
    assert "secret_val" not in src.full_text
