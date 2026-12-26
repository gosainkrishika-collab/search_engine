from __future__ import annotations

import hashlib
import os
import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, HTTPException

from app.models import (
    FindRequest,
    FindResponse,
    FindResult,
    InspectRequest,
    InspectResponse,
    OpenRequest,
    OpenResponse,
    OutlineItem,
)
from app.slicer import (
    clean_text,
    parse_freshness_days,
    parse_iso_date,
    slice_html,
)
from app.store import (
    load_cached_page,
    normalize_url,
    save_page_and_slices,
)

BRAVE_API_KEY = os.getenv("BRAVE_API_KEY", "").strip()
USER_AGENT = "AgentSearchEngine/0.1 (+https://hacktheflame.local)"

STOPWORDS = {
    "the", "a", "an", "and", "or", "for", "of", "to", "in", "on", "with",
    "by", "is", "are", "was", "were", "be", "as", "at", "from", "that", "this",
    "how", "what", "when", "where", "which", "who", "why", "do", "does",
}

HIGH_TRUST_DOMAINS = (
    "docs.stripe.com",
    "docs.python.org",
    "developer.mozilla.org",
    "fastapi.tiangolo.com",
    "docs.github.com",
    "platform.openai.com",
    "ai.google.dev",
    "docs.anthropic.com",
    "datatracker.ietf.org",
    "w3.org",
)

# Fallback corpus so /find works immediately without any API key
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

app = FastAPI(
    title="Agent Search Engine",
    description="Find, inspect, and open exact page slices for AI agents.",
    version="0.1.0",
)


# ---------------------------------------------------------------------------
# Ranking & Role Helpers
# ---------------------------------------------------------------------------

def tokenize(text: str) -> list[str]:
    return [
        t for t in re.findall(r"[a-z0-9_]+", text.lower())
        if len(t) > 1 and t not in STOPWORDS
    ]


def infer_role(url: str, title: str, snippet: str) -> str:
    hay = f"{url} {title} {snippet}".lower()
    if any(k in hay for k in ("changelog", "release-notes", "/releases")):
        return "changelog"
    if any(k in hay for k in ("/pricing", "pricing plan", "billing tiers")):
        return "pricing"
    if any(k in hay for k in ("/reference", "/api/", "api reference", "rfc", "ietf.org")):
        return "api_reference"
    if any(k in hay for k in ("/docs", "docs.", "documentation", "developer.")):
        return "docs"
    if any(k in hay for k in ("/blog", "medium.com", "dev.to")):
        return "blog"
    return "general"


def score_candidate(
    query: str,
    wanted_role: str,
    freshness: str,
    url: str,
    title: str,
    snippet: str,
    date_str: str | None,
    role: str,
) -> tuple[float, str]:
    q_tokens = set(tokenize(query))
    text_tokens = set(tokenize(f"{title} {snippet} {url}"))
    matched = sorted(q_tokens & text_tokens)
    lexical = (len(matched) / len(q_tokens)) if q_tokens else 0.5

    host = urlparse(url).netloc.lower()
    authority = 0.25 if any(host == d or host.endswith(f".{d}") for d in HIGH_TRUST_DOMAINS) else 0.08
    if host.endswith((".gov", ".edu")):
        authority = max(authority, 0.22)

    role_norm = wanted_role.strip().lower()
    role_bonus = 0.0
    role_note = f"role={role}"
    if role_norm not in ("", "any"):
        if role == role_norm:
            role_bonus = 0.15
            role_note = f"matches role '{role_norm}'"
        else:
            role_bonus = -0.10
            role_note = f"role is '{role}' (requested '{role_norm}')"

    max_days = parse_freshness_days(freshness)
    fresh_bonus = 0.0
    date_note = "undated"
    dt = parse_iso_date(date_str)
    if dt:
        age_days = max(0, (datetime.now(timezone.utc) - dt).days)
        date_note = f"updated {date_str}"
        if max_days is not None:
            fresh_bonus = 0.12 if age_days <= max_days else -0.15
        elif age_days <= 180:
            fresh_bonus = 0.08
    elif max_days is not None:
        fresh_bonus = -0.05

    https_bonus = 0.05 if url.startswith("https://") else -0.05
    trust = round(min(1.0, max(0.0, 0.35 * lexical + authority + role_bonus + fresh_bonus + https_bonus + 0.20)), 2)

    match_note = f"matches {', '.join(matched[:4])}" if matched else "semantic/fallback candidate"
    why = f"{role_note}; {match_note}; {date_note}."
    return trust, why


def score_slice(query: str, heading_path: str, search_text: str) -> float:
    q_tokens = tokenize(query)
    if not q_tokens:
        return 0.0
    q_set = set(q_tokens)
    h_tokens = set(tokenize(heading_path))
    b_tokens = tokenize(search_text)
    if not b_tokens and not h_tokens:
        return 0.0
    b_set = set(b_tokens)
    heading_hit = len(q_set & h_tokens) / len(q_set)
    body_hit = len(q_set & b_set) / len(q_set)
    tf_boost = min(1.0, sum(b_tokens.count(t) for t in q_set) / max(1, len(q_set) * 3))
    return round(min(1.0, 0.50 * heading_hit + 0.35 * body_hit + 0.15 * tf_boost), 3)


# ---------------------------------------------------------------------------
# Fetcher & Search Provider
# ---------------------------------------------------------------------------

async def fetch_and_cache(norm_url: str, freshness: str = "any") -> tuple[dict[str, Any], list[dict[str, Any]]]:
    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=15.0,
        headers={"User-Agent": USER_AGENT},
    ) as client:
        try:
            resp = await client.get(norm_url)
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Failed to fetch URL: {exc}") from exc

    final_url = normalize_url(str(resp.url))
    if resp.status_code in (401, 403):
        page_warnings = ["paywall_or_login"]
        if final_url != norm_url:
            page_warnings.append("redirected")
        content_hash = hashlib.sha256(b"").hexdigest()[:16]
        save_page_and_slices(norm_url, final_url, final_url, None, page_warnings, 0, content_hash, [])
        return (
            {
                "url": norm_url,
                "final_url": final_url,
                "title": final_url,
                "page_date": None,
                "warnings": page_warnings,
                "total_tokens": 0,
            },
            [],
        )

    if resp.status_code >= 400:
        raise HTTPException(status_code=502, detail=f"Upstream returned HTTP {resp.status_code}")

    # Decode explicitly as UTF-8 to avoid smart-quote mojibake (e.g. "âs", "âre")
    html = resp.content.decode("utf-8", errors="replace")
    title, page_date, warnings, total_tokens, slices = slice_html(html, final_url, resp.headers, freshness)
    if final_url != norm_url and "redirected" not in warnings:
        warnings.append("redirected")

    content_hash = hashlib.sha256(html.encode("utf-8", errors="ignore")).hexdigest()[:16]
    save_page_and_slices(norm_url, final_url, title, page_date, warnings, total_tokens, content_hash, slices)

    page = {
        "url": norm_url,
        "final_url": final_url,
        "title": title,
        "page_date": page_date,
        "warnings": warnings,
        "total_tokens": total_tokens,
    }
    return page, slices


async def search_brave(query: str, limit: int) -> list[dict[str, Any]]:
    params = {"q": query, "count": max(limit * 2, 10)}
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.get(
            "https://api.search.brave.com/res/v1/web/search",
            params=params,
            headers={
                "Accept": "application/json",
                "X-Subscription-Token": BRAVE_API_KEY,
            },
        )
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
        items.append({
            "url": url,
            "title": title,
            "snippet": snippet,
            "date": dt.date().isoformat() if dt else None,
            "role": infer_role(url, title, snippet),
        })
    return items


# ---------------------------------------------------------------------------
# The 3 Benchmark Endpoints: /find, /inspect, /open
# ---------------------------------------------------------------------------

@app.post("/find", response_model=FindResponse)
async def find(req: FindRequest) -> FindResponse:
    if BRAVE_API_KEY:
        candidates = await search_brave(req.query, req.limit)
        source = "brave"
    else:
        candidates = SEED_CORPUS
        source = "seed_corpus"

    ranked: list[FindResult] = []
    for c in candidates:
        role = c.get("role") or infer_role(c["url"], c["title"], c.get("snippet", ""))
        trust, why = score_candidate(
            query=req.query,
            wanted_role=req.role,
            freshness=req.freshness,
            url=c["url"],
            title=c["title"],
            snippet=c.get("snippet", ""),
            date_str=c.get("date"),
            role=role,
        )
        ranked.append(
            FindResult(
                url=c["url"],
                title=c["title"],
                date=c.get("date"),
                role=role,
                trust_score=trust,
                why_it_fits=why,
            )
        )

    ranked.sort(key=lambda r: r.trust_score, reverse=True)
    return FindResponse(query=req.query, source=source, results=ranked[: req.limit])


@app.post("/inspect", response_model=InspectResponse)
async def inspect(req: InspectRequest) -> InspectResponse:
    norm_url = normalize_url(req.url)
    cached_data = None if req.force_refresh else load_cached_page(norm_url)

    if cached_data:
        page, slices = cached_data
        cached = True
    else:
        page, slices = await fetch_and_cache(norm_url, req.freshness)
        cached = False

    outline = [
        OutlineItem(
            slice_id=s["slice_id"],
            type=s["type"],
            heading=s["heading"],
            heading_path=s["heading_path"],
            est_tokens=s["est_tokens"],
            score=score_slice(req.query, s["heading_path"], s["search_text"]),
            rows=s.get("rows"),
        )
        for s in slices
    ]
    outline.sort(key=lambda item: item.score, reverse=True)

    return InspectResponse(
        url=norm_url,
        final_url=page["final_url"],
        title=page["title"],
        date=page["page_date"],
        cached=cached,
        warnings=page["warnings"],
        total_page_tokens=page["total_tokens"],
        outline=outline,
    )


@app.post("/open", response_model=OpenResponse)
async def open_slice(req: OpenRequest) -> OpenResponse:
    norm_url = normalize_url(req.url)
    cached_data = load_cached_page(norm_url)
    if cached_data:
        page, slices = cached_data
    else:
        page, slices = await fetch_and_cache(norm_url)

    target_id = req.slice_id.strip()
    match = next((s for s in slices if s["slice_id"] == target_id), None)
    if not match:
        available = [s["slice_id"] for s in slices[:15]]
        raise HTTPException(
            status_code=404,
            detail=f"slice_id '{target_id}' not found. Call /inspect first. Available: {available}",
        )

    return OpenResponse(
        url=norm_url,
        final_url=page["final_url"],
        slice_id=match["slice_id"],
        type=match["type"],
        heading_path=match["heading_path"],
        date=page["page_date"],
        est_tokens=match["est_tokens"],
        warnings=page["warnings"],
        content=match["content"],
    )