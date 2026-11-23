"""Web article extractor using Hermes web_extract seam with SSRF-safe httpx fallback."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx

from .errors import UnsafeUrlError
from .html_clean import clean_html
from .models import IngestedSource, IngestionConfig, bound_text
from .safety import assert_safe_url, create_http_client

_TEXT_MIME_TYPES = frozenset({"text/plain", "text/markdown", "text/x-markdown"})
_HTML_MIME_TYPES = frozenset({"text/html", "application/xhtml+xml"})


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _try_web_extract(
    url: str,
    dispatch_tool: Callable[[str, dict[str, Any]], str],
) -> tuple[str, str] | None:
    """Attempt Hermes web_extract tool; return (title, text) or None to trigger fallback."""
    try:
        raw = dispatch_tool("web_extract", {"urls": [url]})
        if not isinstance(raw, str) or not raw.strip():
            return None
        parsed = json.loads(raw)
    except Exception:
        return None

    if not isinstance(parsed, dict):
        return None

    results = parsed.get("results")
    entry: dict[str, Any] | None = None
    if isinstance(results, list) and results and isinstance(results[0], dict):
        entry = results[0]
    elif "content" in parsed or "text" in parsed:
        entry = parsed

    if entry is None or entry.get("error"):
        return None

    text = entry.get("content") or entry.get("text") or entry.get("raw_content") or ""
    if not isinstance(text, str) or not text.strip():
        return None

    title = entry.get("title")
    title_str = " ".join(title.split()) if isinstance(title, str) and title.strip() else ""
    return title_str, text.strip()


def _normalize_plain(text: str) -> str:
    lines = [re.sub(r"[ \t\r\f\v]+", " ", line).strip() for line in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _build_ok_source(
    *,
    url: str,
    title: str,
    user_focus: str,
    raw_text: str,
    language: str | None,
    fetched_at: str,
    cfg: IngestionConfig,
    redact_fn: Callable[[str], str] | None,
    warning: str | None = None,
) -> IngestedSource:
    fallback_title = title or urlsplit(url).netloc or url
    full_text = raw_text[: cfg.max_full_chars]
    if redact_fn is not None:
        full_text = redact_fn(full_text)
    excerpt, truncated = bound_text(full_text, cfg.max_inline_chars)
    if redact_fn is not None:
        excerpt = redact_fn(excerpt)

    return IngestedSource(
        kind="url",
        ref=url,
        title=fallback_title,
        user_focus=user_focus,
        full_text=full_text,
        excerpt=excerpt,
        truncated=truncated or len(raw_text) > cfg.max_full_chars,
        char_count=len(full_text),
        language=language,
        fetched_at=fetched_at,
        status="ok",
        warning=warning,
    )


def _error_source(
    *,
    url: str,
    user_focus: str,
    fetched_at: str,
    warning: str,
) -> IngestedSource:
    return IngestedSource(
        kind="url",
        ref=url,
        title=urlsplit(url).netloc or url,
        user_focus=user_focus,
        full_text="",
        excerpt="",
        truncated=False,
        char_count=0,
        language=None,
        fetched_at=fetched_at,
        status="error",
        warning=warning,
    )


def fetch_web(
    url: str,
    *,
    user_focus: str = "",
    config: IngestionConfig | None = None,
    dispatch_tool: Callable[[str, dict[str, Any]], str] | None = None,
    http_client: httpx.Client | None = None,
    resolver: Callable[[str], Sequence[str]] | None = None,
    redact_fn: Callable[[str], str] | None = None,
    now_iso: str | None = None,
) -> IngestedSource:
    """Fetch and clean a web page with mandatory SSRF checks and bounded reads."""
    cfg = config or IngestionConfig()
    fetched_at = now_iso or _utc_now_iso()

    # Step 1: Mandatory SSRF gate before any tool dispatch or network connection.
    assert_safe_url(url, resolver=resolver)

    # Step 2: Fast path via Hermes web_extract when available.
    if dispatch_tool is not None:
        extracted = _try_web_extract(url, dispatch_tool)
        if extracted is not None:
            ext_title, ext_text = extracted
            return _build_ok_source(
                url=url,
                title=ext_title,
                user_focus=user_focus,
                raw_text=ext_text,
                language=None,
                fetched_at=fetched_at,
                cfg=cfg,
                redact_fn=redact_fn,
            )

    # Step 3: Direct SSRF-safe HTTP streaming with manual redirect validation.
    owns_client = http_client is None
    client = http_client or create_http_client(timeout=cfg.timeout_seconds)
    current_url = url
    try:
        for _ in range(cfg.max_redirects + 1):
            with client.stream("GET", current_url, follow_redirects=False) as response:
                if 300 <= response.status_code < 400:
                    location = response.headers.get("location")
                    if not location:
                        return _error_source(
                            url=url,
                            user_focus=user_focus,
                            fetched_at=fetched_at,
                            warning=f"Redirect ({response.status_code}) missing Location header.",
                        )
                    next_url = urljoin(current_url, location)
                    assert_safe_url(next_url, resolver=resolver)
                    current_url = next_url
                    continue

                if response.status_code >= 400:
                    return _error_source(
                        url=url,
                        user_focus=user_focus,
                        fetched_at=fetched_at,
                        warning=f"HTTP {response.status_code} while fetching {current_url}.",
                    )

                raw_ct = response.headers.get("content-type", "")
                mime = raw_ct.split(";", 1)[0].strip().lower()
                if mime and mime not in _HTML_MIME_TYPES and mime not in _TEXT_MIME_TYPES:
                    return _error_source(
                        url=url,
                        user_focus=user_focus,
                        fetched_at=fetched_at,
                        warning="Binary/PDF URLs are not yet supported in v1; paste key excerpts or summarize the topic.",
                    )

                chunks: list[bytes] = []
                total_bytes = 0
                byte_capped = False
                for chunk in response.iter_bytes():
                    if not chunk:
                        continue
                    remaining = cfg.max_download_bytes - total_bytes
                    if remaining <= 0:
                        byte_capped = True
                        break
                    if len(chunk) > remaining:
                        chunks.append(chunk[:remaining])
                        total_bytes += remaining
                        byte_capped = True
                        break
                    chunks.append(chunk)
                    total_bytes += len(chunk)

                encoding = response.encoding or "utf-8"
                decoded = b"".join(chunks).decode(encoding, errors="replace")
                break
        else:
            return _error_source(
                url=url,
                user_focus=user_focus,
                fetched_at=fetched_at,
                warning=f"Exceeded maximum redirects ({cfg.max_redirects}).",
            )
    except UnsafeUrlError:
        raise
    except Exception as exc:
        return _error_source(
            url=url,
            user_focus=user_focus,
            fetched_at=fetched_at,
            warning=f"Failed to fetch URL: {exc}",
        )
    finally:
        if owns_client:
            client.close()

    is_html = mime in _HTML_MIME_TYPES or (not mime and "<html" in decoded[:512].lower())
    if is_html:
        cleaned = clean_html(decoded)
        title = cleaned.title
        text = cleaned.text
        language = cleaned.language
    else:
        title = ""
        text = _normalize_plain(decoded)
        language = None

    if not text:
        return _error_source(
            url=url,
            user_focus=user_focus,
            fetched_at=fetched_at,
            warning="Fetched page contained no readable text.",
        )

    warning = f"Download capped at {cfg.max_download_bytes:,} bytes." if byte_capped else None
    return _build_ok_source(
        url=url,
        title=title,
        user_focus=user_focus,
        raw_text=text,
        language=language,
        fetched_at=fetched_at,
        cfg=cfg,
        redact_fn=redact_fn,
        warning=warning,
    )
