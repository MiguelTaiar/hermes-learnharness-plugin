"""Input classification, YouTube video-ID extraction, and URL credential stripping."""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .models import ClassifiedInput

YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
CREDENTIAL_QUERY_KEYS = frozenset(
    {
        "token",
        "api_key",
        "apikey",
        "key",
        "secret",
        "password",
        "auth",
        "access_token",
    }
)
URL_RE = re.compile(r"(?:https?|file|ftp)://[^\s<>\"']+", re.IGNORECASE)


def strip_url_credentials(url: str) -> str:
    """Strip URL userinfo (user:pass@) and credential-named query parameters."""
    parsed = urlsplit(url)
    netloc = parsed.netloc
    if "@" in netloc:
        netloc = netloc.rsplit("@", 1)[1]

    query = parsed.query
    if query:
        kept_pairs = [
            (k, v)
            for k, v in parse_qsl(query, keep_blank_values=True)
            if k.lower() not in CREDENTIAL_QUERY_KEYS
        ]
        query = urlencode(kept_pairs, doseq=True)

    return urlunsplit((parsed.scheme, netloc, parsed.path, query, parsed.fragment))


def extract_youtube_video_id(url: str) -> str | None:
    """Extract and validate an 11-char YouTube video ID from any supported URL form."""
    parsed = urlsplit(url)
    if parsed.scheme.lower() not in ("http", "https"):
        return None
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]

    candidate: str | None = None
    path_parts = [part for part in parsed.path.split("/") if part]

    if host == "youtu.be":
        if path_parts:
            candidate = path_parts[0]
    elif host in ("youtube.com", "m.youtube.com"):
        if path_parts and path_parts[0] == "watch":
            for key, val in parse_qsl(parsed.query, keep_blank_values=True):
                if key == "v" and val:
                    candidate = val
                    break
        elif len(path_parts) >= 2 and path_parts[0] in ("shorts", "live", "embed"):
            candidate = path_parts[1]
    elif (
        host == "youtube-nocookie.com"
        and len(path_parts) >= 2
        and path_parts[0] == "embed"
    ):
        candidate = path_parts[1]

    if candidate and YOUTUBE_ID_RE.fullmatch(candidate):
        return candidate
    return None


def classify_input(raw_input: str) -> ClassifiedInput:
    """Classify raw /learn input into topic, youtube, or url while preserving user_focus."""
    stripped = raw_input.strip()
    match = URL_RE.search(stripped)
    if match is None:
        return ClassifiedInput(
            kind="topic",
            raw_input=raw_input,
            url=None,
            video_id=None,
            user_focus="",
        )

    raw_url = match.group(0).rstrip(".,);]")
    end_idx = match.start() + len(raw_url)
    before = stripped[: match.start()].strip()
    after = stripped[end_idx:].strip()
    focus = " ".join(part for part in (before, after) if part)
    focus = " ".join(focus.split())

    clean_url = strip_url_credentials(raw_url)
    video_id = extract_youtube_video_id(clean_url)
    if video_id is not None:
        return ClassifiedInput(
            kind="youtube",
            raw_input=raw_input,
            url=clean_url,
            video_id=video_id,
            user_focus=focus,
        )
    return ClassifiedInput(
        kind="url",
        raw_input=raw_input,
        url=clean_url,
        video_id=None,
        user_focus=focus,
    )
