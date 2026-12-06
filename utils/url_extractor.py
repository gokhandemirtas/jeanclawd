"""URL detection and page content extraction."""

from __future__ import annotations

import asyncio
import os
import re

import httpx

_URL_RE = re.compile(r"https?://[^\s<>\"')\]]+")
_THINK_RE = re.compile(r"<\|?think(?:ing)?\|?>.*?</\|?think(?:ing)?\|?>", re.DOTALL | re.IGNORECASE)
_CHANNEL_MARKER = "<|message|>"

# Raw fetch ceiling — always higher than the compaction target so there is
# enough material for the LLM to summarise from.
_RAW_FETCH_CHARS = 20_000

# Maximum chars of URL content kept in the conversation context per turn.
# Scale to ~10% of your model's context window in characters:
#   8k-token model  (~32k chars)  → 3000
#   32k-token model (~128k chars) → 8000
#   128k-token model (~512k chars) → 20000
URL_CONTENT_MAX_CHARS: int = int(os.environ.get("URL_CONTENT_MAX_CHARS", "5000"))


def extract_urls(text: str) -> list[str]:
    return _URL_RE.findall(text)


def _strip_model_artifacts(text: str) -> str:
    """Remove thinking blocks and channel markers that some models emit."""
    text = _THINK_RE.sub("", text)
    if _CHANNEL_MARKER in text:
        text = text.rsplit(_CHANNEL_MARKER, 1)[-1]
    return text.strip()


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
        body = re.sub(r"\s+", " ", soup.get_text(" ", strip=True))[:_RAW_FETCH_CHARS]
        return title_text, body
    except Exception as exc:
        return "", f"[Could not fetch page: {exc}]"


def _compact_sync(content: str, url: str, title: str, target_chars: int) -> str:
    """LLM-summarise page content down to target_chars. Runs in a thread."""
    from pydantic import BaseModel
    from utils.llm_structured_output import generate_structured_output

    class _Summary(BaseModel):
        summary: str

    subject = title or url
    prompt = (
        f"Summarise the following web page content. "
        f"Keep all key facts, figures, names, dates, and conclusions. "
        f"Target length: around {target_chars // 5} words.\n\n"
        f"Page: {subject}\n\n{content[:_RAW_FETCH_CHARS]}"
    )
    try:
        result = generate_structured_output(
            model_name=os.environ["MODEL_GENERALIST"],
            user_prompt=prompt,
            system_prompt="You are a precise summariser. Return only the summary — no preamble.",
            pydantic_model=_Summary,
            max_tokens=max(256, target_chars // 4),
        )
        return _strip_model_artifacts(result.summary)
    except Exception:
        return content[:target_chars]


async def fetch_url(url: str) -> tuple[str, str]:
    """Return (title, body) for a URL, fetched in a thread pool."""
    return await asyncio.to_thread(_fetch_page_sync, url)


async def compact_url_content(content: str, url: str, title: str) -> str:
    """Summarise content down to URL_CONTENT_MAX_CHARS using the generalist model."""
    return await asyncio.to_thread(_compact_sync, content, url, title, URL_CONTENT_MAX_CHARS)
