from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import httpx
from fastapi import HTTPException

from app.slicer import clean_text, parse_iso_date

BRAVE_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"
BRAVE_API_KEY = os.getenv("BRAVE_API_KEY", "").strip()


async def search_brave(
    query: str,
    limit: int = 10,
    api_key: str | None = None,
    role_classifier: Callable[[str, str, str], str] | None = None,
) -> list[dict[str, Any]]:
    """
    Query the Brave Web Search API and return normalized candidates matching
    the same dict shape as app.providers.seed.search_seed.
    """
    token = (os.getenv("BRAVE_API_KEY", "") if api_key is None else api_key).strip()
    if not token:
        raise HTTPException(
            status_code=500,
            detail="BRAVE_API_KEY is not set. Configure it or fall back to app.providers.seed.",
        )

    # Brave Search API caps count at 20 per request
    params = {"q": query, "count": min(20, max(limit * 2, 10))}
    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            resp = await client.get(
                BRAVE_SEARCH_URL,
                params=params,
                headers={
                    "Accept": "application/json",
                    "X-Subscription-Token": token,
                },
            )
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Brave Search request failed: {exc}") from exc

    if resp.status_code >= 400:
        raise HTTPException(status_code=502, detail=f"Brave Search error: HTTP {resp.status_code}")

    data = resp.json()
    items: list[dict[str, Any]] = []
    for r in data.get("web", {}).get("results", []):
        url = r.get("url")
        if not url:
            continue
        title = clean_text(r.get("title") or url)
        snippet = clean_text(r.get("description") or "")
        raw_date = r.get("page_age") or r.get("age")
        dt = parse_iso_date(str(raw_date)) if raw_date else None
        role = role_classifier(url, title, snippet) if role_classifier else None
        items.append({
            "url": url,
            "title": title,
            "snippet": snippet,
            "date": dt.date().isoformat() if dt else None,
            "role": role,
        })
    return items
