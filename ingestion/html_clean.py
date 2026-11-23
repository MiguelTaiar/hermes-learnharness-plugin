"""Pure stdlib HTML-to-readable-text and title extractor."""

from __future__ import annotations

import re
from dataclasses import dataclass
from html import unescape
from html.parser import HTMLParser

_SKIP_TAGS = frozenset(
    {
        "script",
        "style",
        "noscript",
        "svg",
        "nav",
        "header",
        "footer",
        "aside",
        "template",
        "iframe",
    }
)
_BLOCK_TAGS = frozenset(
    {
        "p",
        "div",
        "section",
        "article",
        "main",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "li",
        "blockquote",
        "pre",
        "tr",
        "br",
        "hr",
    }
)
_VOID_TAGS = frozenset({"br", "hr", "img", "input", "meta", "link"})


@dataclass(frozen=True, slots=True)
class CleanedHtml:
    title: str
    text: str
    language: str | None = None


class _ReadableHtmlParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.language: str | None = None
        self.title_parts: list[str] = []
        self.body_parts: list[str] = []
        self.article_parts: list[str] = []

        self._skip_depth = 0
        self._in_title = False
        self._article_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if lower == "html" and self.language is None:
            for key, val in attrs:
                if key.lower() == "lang" and val and val.strip():
                    self.language = val.strip().split(",")[0].strip()
                    break

        if lower in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return

        if lower == "title":
            self._in_title = True
            return

        if lower in ("article", "main"):
            self._article_depth += 1

        if lower in _BLOCK_TAGS:
            self._emit_break()

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if self._skip_depth == 0 and lower in _BLOCK_TAGS:
            self._emit_break()

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in _SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if lower == "title":
            self._in_title = False
            return
        if lower in ("article", "main") and self._article_depth > 0:
            self._emit_break()
            self._article_depth -= 1
            return
        if lower in _BLOCK_TAGS and lower not in _VOID_TAGS:
            self._emit_break()

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
            return
        self.body_parts.append(data)
        if self._article_depth > 0:
            self.article_parts.append(data)

    def handle_entityref(self, name: str) -> None:
        self.handle_data(unescape(f"&{name};"))

    def handle_charref(self, name: str) -> None:
        self.handle_data(unescape(f"&#{name};"))

    def _emit_break(self) -> None:
        self.body_parts.append("\n\n")
        if self._article_depth > 0:
            self.article_parts.append("\n\n")


def _normalize_whitespace(raw: str) -> str:
    lines = [re.sub(r"[ \t\r\f\v]+", " ", line).strip() for line in raw.splitlines()]
    joined = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


def clean_html(raw_html: str) -> CleanedHtml:
    """Extract page title, language, and clean readable text from HTML."""
    parser = _ReadableHtmlParser()
    parser.feed(raw_html)
    parser.close()

    title = re.sub(r"\s+", " ", unescape("".join(parser.title_parts))).strip()
    article_text = _normalize_whitespace("".join(parser.article_parts))
    body_text = _normalize_whitespace("".join(parser.body_parts))

    chosen = article_text if len(article_text) >= 40 or not body_text else body_text
    if not chosen:
        chosen = article_text or body_text

    return CleanedHtml(title=title, text=chosen, language=parser.language)
