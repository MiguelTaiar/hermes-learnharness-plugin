"""Tests for input classification, credential stripping, and SSRF safety."""

from __future__ import annotations

import sys
import types
from collections.abc import Callable

import httpx
import pytest

from ingestion.classify import classify_input, extract_youtube_video_id, strip_url_credentials
from ingestion.errors import UnsafeUrlError
from ingestion.safety import assert_safe_url, create_http_client, is_safe_url


def test_classify_input_handles_topics_and_all_youtube_forms() -> None:
    topic = classify_input("transformer self-attention scaling")
    assert topic.kind == "topic"
    assert topic.url is None
    assert topic.video_id is None

    urls = [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://m.youtube.com/watch?v=dQw4w9WgXcQ&t=42s",
        "https://youtu.be/dQw4w9WgXcQ?si=abc",
        "https://www.youtube.com/shorts/dQw4w9WgXcQ",
        "https://www.youtube.com/live/dQw4w9WgXcQ",
        "https://www.youtube.com/embed/dQw4w9WgXcQ",
    ]
    for url in urls:
        classified = classify_input(f"{url} focus on KV cache")
        assert classified.kind == "youtube"
        assert classified.video_id == "dQw4w9WgXcQ"
        assert classified.user_focus == "focus on KV cache"

    # Invalid 10-char or 12-char video IDs fall back to generic url, not youtube
    assert extract_youtube_video_id("https://youtu.be/short_id") is None
    assert extract_youtube_video_id("https://youtu.be/too_long_id_12") is None
    non_yt = classify_input("https://youtu.be/short_id")
    assert non_yt.kind == "url"
    assert non_yt.video_id is None


def test_strip_url_credentials_removes_userinfo_and_secret_params() -> None:
    dirty = "https://alice:s3cr3t@example.com/watch?v=dQw4w9WgXcQ&token=abc&api_key=xyz&page=2#sec"
    clean = strip_url_credentials(dirty)
    assert "alice" not in clean
    assert "s3cr3t" not in clean
    assert "token=" not in clean
    assert "api_key=" not in clean
    assert "v=dQw4w9WgXcQ" in clean
    assert "page=2" in clean
    assert clean.endswith("#sec")


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "ftp://example.com/archive.tar.gz",
        "http://127.0.0.1/admin",
        "http://[::1]/admin",
        "http://localhost:8080/health",
        "http://10.0.0.5/internal",
        "http://172.16.4.2/internal",
        "http://192.168.1.10/router",
        "http://169.254.169.254/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://[fd00:ec2::254]/latest/meta-data/",
        "http://100.64.0.1/internal",
        "http://[::ffff:169.254.169.254]/",
        "http://[::ffff:127.0.0.1]/",
    ],
)
def test_ssrf_blocks_dangerous_urls(
    bad_url: str, public_resolver: Callable[[str], list[str]]
) -> None:
    with pytest.raises(UnsafeUrlError):
        assert_safe_url(bad_url, resolver=public_resolver)
    assert is_safe_url(bad_url, resolver=public_resolver) is False


def test_ssrf_blocks_dns_rebinding_and_allows_public_ip(
    public_resolver: Callable[[str], list[str]],
) -> None:
    assert (
        assert_safe_url("https://example.com/post", resolver=public_resolver)
        == "https://example.com/post"
    )
    assert is_safe_url("https://example.com/post", resolver=public_resolver) is True

    with pytest.raises(UnsafeUrlError, match="non-public IPv4"):
        assert_safe_url("https://evil.example/post", resolver=lambda _h: ["10.1.2.3"])

    def _fail_dns(_host: str) -> list[str]:
        raise OSError("DNS failed")

    with pytest.raises(UnsafeUrlError, match="DNS resolution failed"):
        assert_safe_url("https://missing.example/post", resolver=_fail_dns)


def test_safety_delegates_to_hermes_tools_url_safety_when_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_tools = types.ModuleType("tools")
    fake_url_safety = types.ModuleType("tools.url_safety")
    seen_urls: list[str] = []

    def fake_is_safe_url(url: str) -> bool:
        seen_urls.append(url)
        return "blocked" not in url

    def fake_create_client(**kwargs: object) -> httpx.Client:
        return httpx.Client(
            transport=httpx.MockTransport(lambda _req: httpx.Response(200)), **kwargs
        )  # type: ignore[arg-type]

    fake_url_safety.is_safe_url = fake_is_safe_url  # type: ignore[attr-defined]
    fake_url_safety.create_ssrf_safe_client = fake_create_client  # type: ignore[attr-defined]
    fake_tools.url_safety = fake_url_safety  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tools", fake_tools)
    monkeypatch.setitem(sys.modules, "tools.url_safety", fake_url_safety)

    assert assert_safe_url("https://example.com/article") == "https://example.com/article"
    assert seen_urls == ["https://example.com/article"]

    with pytest.raises(UnsafeUrlError):
        assert_safe_url("https://blocked.example.com/")

    client = create_http_client(timeout=5.0)
    try:
        assert isinstance(client, httpx.Client)
    finally:
        client.close()
