from __future__ import annotations

import re
from typing import Any

from app.models import SearchCandidate

# Curated fallback corpus so /find works immediately without any API key
SEED_CORPUS: list[dict[str, Any]] = [
    {
        "url": "https://docs.stripe.com/webhooks",
        "title": "Receive Stripe events in your webhook endpoint",
        "snippet": "Webhook delivery, retries, exponential backoff, signatures, and event handling.",
        "date": "2026-11-12",
        "role": "docs",
    },
    {
        "url": "https://fastapi.tiangolo.com/tutorial/first-steps/",
        "title": "FastAPI First Steps",
        "snippet": "Official tutorial for creating endpoints, path operations, and OpenAPI docs in FastAPI.",
        "date": "2026-10-01",
        "role": "docs",
    },
    {
        "url": "https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/429",
        "title": "429 Too Many Requests - HTTP | MDN",
        "snippet": "HTTP 429 response status code, rate limiting, and Retry-After header usage.",
        "date": "2026-08-20",
        "role": "api_reference",
    },
    {
        "url": "https://docs.python.org/3/library/sqlite3.html",
        "title": "sqlite3 — DB-API 2.0 interface for SQLite databases",
        "snippet": "Official Python standard library reference for SQLite connections, queries, and transactions.",
        "date": "2026-09-15",
        "role": "api_reference",
    },
]


def _word_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", (text or "").lower()))


def get_seed_candidates() -> list[dict[str, Any]]:
    """Return a fresh copy of all seed candidates as dicts."""
    return [dict(item) for item in SEED_CORPUS]


def get_seed_models() -> list[SearchCandidate]:
    """Return validated SearchCandidate models from app.models."""
    return [SearchCandidate(**item) for item in SEED_CORPUS]


def search_seed(query: str, limit: int = 10) -> list[dict[str, Any]]:
    """
    Match the same (query, limit) interface as live providers like brave.py.
    Prioritizes candidates overlapping query terms, while keeping fallbacks
    so /find's trust/role/freshness scorer always has candidates to rank.
    """
    q_tokens = _word_tokens(query)
    if not q_tokens:
        return get_seed_candidates()[:limit]

    scored: list[tuple[int, dict[str, Any]]] = []
    for item in SEED_CORPUS:
        hay_tokens = _word_tokens(f"{item['title']} {item['snippet']} {item['url']}")
        overlap = len(q_tokens & hay_tokens)
        scored.append((overlap, dict(item)))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    matched = [item for overlap, item in scored if overlap > 0]
    candidates = matched if matched else [item for _, item in scored]
    return candidates[: max(limit, len(SEED_CORPUS))] if len(candidates) < limit else candidates[:limit]