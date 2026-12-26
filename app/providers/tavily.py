from __future__ import annotations

import os
from collections.abc import Callable
from datetime import timezone
from email.utils import parsedate_to_datetime
from typing import Any

import httpx
from fastapi import HTTPException

from app.slicer import clean_text, parse_iso_date

TAVILY_SEARCH_URL = "https://api.tavily.com/search"
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()


def _parse_tavily_date(raw: str | None) -> str | None:
    """Tavily returns RFC 2822 dates (e.g. 'Wed, 10 Jun 2026 08:30:00 GMT') or ISO strings."""
    if not raw:
        return None
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).date().isoformat()
    except (TypeError, ValueError):
        dt = parse_iso_date(raw)
        return dt.date().isoformat() if dt else None


async def search_tavily(
    query: str,
    limit: int = 10,
    api_key: str | None = None,
    role_classifier: Callable[[str, str, str], str] | None = None,
    search_depth: str = "basic",
) -> list[dict[str, Any]]:
    """
    Query the Tavily Search REST API and return normalized candidates matching
    the same dict shape as app.providers.seed.search_seed and brave.search_brave.
    """
    token = (os.getenv("TAVILY_API_KEY", "") if api_key is None else api_key).strip()
    if not token:
        raise HTTPException(
            status_code=500,
            detail="TAVILY_API_KEY is not set. Configure it or fall back to another provider.",
        )

    payload = {
        "query": query,
        "search_depth": search_depth,
        "include_published_date": True,
        "max_results": min(20, max(limit * 2, 10)),
    }

    async with httpx.AsyncClient(timeout=15.0) as client:
        try:
            resp = await client.post(
                TAVILY_SEARCH_URL,
                json=payload,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
            )
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Tavily Search request failed: {exc}") from exc

    if resp.status_code >= 400:
        raise HTTPException(status_code=502, detail=f"Tavily Search error: HTTP {resp.status_code}")

    data = resp.json()
    items: list[dict[str, Any]] = []
    for r in data.get("results", []):
        url = r.get("url")
        if not url:
            continue
        title = clean_text(r.get("title") or url)
        snippet = clean_text(r.get("content") or "")
        date_str = _parse_tavily_date(r.get("published_date"))
        role = role_classifier(url, title, snippet) if role_classifier else None
        items.append({
            "url": url,
            "title": title,
            "snippet": snippet,
            "date": date_str,
            "role": role,
        })
    return items
