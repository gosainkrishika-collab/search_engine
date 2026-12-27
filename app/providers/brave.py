from __future__ import annotations

import os
import re
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
from fastapi import HTTPException

from app.slicer import clean_text, parse_iso_date

BRAVE_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"
BRAVE_API_KEY = os.getenv("BRAVE_API_KEY", "").strip()

_RELATIVE_AGE_RE = re.compile(
    r"^\s*(?:about\s+|an?\s+)?(\d+)?\s*(minute|hour|day|week|month|year)s?\s+ago\s*$",
    re.IGNORECASE,
)


def _parse_brave_date(raw: str | None) -> str | None:
    """Parse Brave ``page_age`` (ISO) or ``age`` (relative / short date) strings."""
    if not raw:
        return None
    text = str(raw).strip()
    if not text:
        return None

    dt = parse_iso_date(text)
    if dt:
        return dt.date().isoformat()

    today = datetime.now(timezone.utc).date()
    lower = text.lower()
    if lower in ("today", "just now"):
        return today.isoformat()
    if lower == "yesterday":
        return (today - timedelta(days=1)).isoformat()

    match = _RELATIVE_AGE_RE.match(lower)
    if match:
        amount = int(match.group(1) or 1)
        unit = match.group(2)
        if unit in ("minute", "hour"):
            return today.isoformat()
        if unit == "day":
            return (today - timedelta(days=amount)).isoformat()
        if unit == "week":
            return (today - timedelta(weeks=amount)).isoformat()
        if unit == "month":
            return (today - timedelta(days=amount * 30)).isoformat()
        if unit == "year":
            return (today - timedelta(days=amount * 365)).isoformat()

    for fmt in ("%b %d, %Y", "%B %d, %Y"):
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue

    return None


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
        date_str = _parse_brave_date(str(raw_date)) if raw_date else None
        role = role_classifier(url, title, snippet) if role_classifier else None
        items.append({
            "url": url,
            "title": title,
            "snippet": snippet,
            "date": date_str,
            "role": role,
        })
    return items
