"""Tests for pure stdlib HTML-to-text cleaner."""

from __future__ import annotations

from ingestion.html_clean import clean_html


def test_clean_html_prefers_article_and_strips_chrome_and_scripts() -> None:
    html = """
    <!doctype html>
    <html lang="en">
      <head>
        <title>Attention &amp; Scaling &mdash; Notes</title>
        <style>body { color: red; }</style>
        <script>console.log("secret_js");</script>
      </head>
      <body>
        <header><nav>Home | Docs | Pricing</nav></header>
        <aside>Related Ads</aside>
        <article>
          <h1>Scaled Dot-Product Attention</h1>
          <p>Queries and keys are multiplied&#x2192;then scaled by sqrt(d_k).</p>
          <p>Softmax normalizes the weights across tokens.</p>
          <svg><text>SVG Noise</text></svg>
          <noscript>Enable JS</noscript>
        </article>
        <footer>Copyright 2026</footer>
      </body>
    </html>
    """
    cleaned = clean_html(html)
    assert cleaned.title == "Attention & Scaling — Notes"
    assert cleaned.language == "en"
    assert "Scaled Dot-Product Attention" in cleaned.text
    assert "Queries and keys are multiplied→then scaled by sqrt(d_k)." in cleaned.text
    assert "Softmax normalizes the weights across tokens." in cleaned.text
    for noise in (
        "Home | Docs",
        "Related Ads",
        "Copyright 2026",
        "secret_js",
        "SVG Noise",
        "Enable JS",
    ):
        assert noise not in cleaned.text


def test_clean_html_falls_back_to_body_when_no_article_or_main() -> None:
    html = """
    <html>
      <head><title>Plain Page</title></head>
      <body>
        <div>First paragraph with enough detail.</div>
        <p>Second paragraph follows cleanly.</p>
      </body>
    </html>
    """
    cleaned = clean_html(html)
    assert cleaned.title == "Plain Page"
    assert (
        cleaned.text == "First paragraph with enough detail.\n\nSecond paragraph follows cleanly."
    )
