"""URL detection and page content extraction."""

from __future__ import annotations

import asyncio
import re

import httpx

_URL_RE = re.compile(r"https?://[^\s<>\"')\]]+")
_MAX_PAGE_CHARS = 10_000


def extract_urls(text: str) -> list[str]:
    return _URL_RE.findall(text)


def _fetch_page_sync(url: str) -> tuple[str, str]:
    """Return (title, body) extracted from the page. Runs in a thread."""
    from bs4 import BeautifulSoup

    try:
        response = httpx.get(
            url,
            timeout=10.0,
            follow_redirects=True,
            headers={"User-Agent": "jeanclawd/1.0"},
        )
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
            tag.decompose()
        title = soup.find("title")
        title_text = title.get_text(strip=True) if title else ""
        body = re.sub(r"\s+", " ", soup.get_text(" ", strip=True))[:_MAX_PAGE_CHARS]
        return title_text, body
    except Exception as exc:
        return "", f"[Could not fetch page: {exc}]"


async def fetch_url(url: str) -> tuple[str, str]:
    """Return (title, body) for a URL, fetched in a thread pool."""
    return await asyncio.to_thread(_fetch_page_sync, url)
