from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.models import (
    CONTRACT_VERSION,
    AccountCredentials,
    ErrorCode,
    FindRequest,
    FindResponse,
    FindResult,
    InspectRequest,
    InspectResponse,
    OpenRequest,
    OpenResponse,
    OutlineItem,
    WarningItem,
)
from app.providers.benchmark_source import search_benchmark_source
from app.providers.brave import search_brave
from app.providers.seed import search_seed
from app.providers.tavily import search_tavily
from app.slicer import (
    estimate_tokens,
    make_warning,
    parse_iso_date,
    slice_html,
)
from app.store import (
    load_cached_page,
    load_single_slice,
    normalize_url,
    save_page_and_slices,
)

USER_AGENT = "AgentSearchEngine/0.2 (+https://hacktheflame.local)"

MAX_FIND_INSPECT_BYTES = 64 * 1024   # 64 KiB
MAX_OPEN_BYTES = 256 * 1024          # 256 KiB
MAX_FIND_RESULTS = 10
MAX_OUTLINE_SLICES = 200
FETCH_TIMEOUT_SECONDS = 15.0

STOPWORDS = {
    "the", "a", "an", "and", "or", "for", "of", "to", "in", "on", "with",
    "by", "is", "are", "was", "were", "be", "as", "at", "from", "that", "this",
    "how", "what", "when", "where", "which", "who", "why", "do", "does",
}

HIGH_TRUST_DOMAINS = (
    "docs.stripe.com",
    "docs.python.org",
    "peps.python.org",
    "developer.mozilla.org",
    "fastapi.tiangolo.com",
    "docs.github.com",
    "platform.openai.com",
    "ai.google.dev",
    "docs.anthropic.com",
    "datatracker.ietf.org",
    "www.iana.org",
    "iana.org",
    "w3.org",
    "www.postgresql.org",
    "postgresql.org",
    "go.dev",
    "docs.djangoproject.com",
    "djangoproject.com",
    "www.ruby-lang.org",
    "ruby-lang.org",
    "sqlite.org",
    "sec.gov",
    "www.sec.gov",
    "census.gov",
    "statcan.gc.ca",
    "aclanthology.org",
    "docs.aws.amazon.com",
    "cloud.google.com",
    "developers.cloudflare.com",
    "supremecourt.gov",
    "courtlistener.com",
    "law.justia.com",
    "en.wikipedia.org",
)


class ContractError(Exception):
    def __init__(self, code: ErrorCode, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


app = FastAPI(
    title="Agent Search Engine",
    description="agent-search/1 compliant search engine: /find, /inspect, /open.",
    version="0.2.0",
)


# ---------------------------------------------------------------------------
# agent-search/1 Error Handlers
# ---------------------------------------------------------------------------

def _error_json(code: ErrorCode, message: str, status_code: int) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message}},
    )


@app.exception_handler(ContractError)
async def contract_error_handler(_: Request, exc: ContractError) -> JSONResponse:
    return _error_json(exc.code, exc.message, exc.status_code)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    first = exc.errors()[0] if exc.errors() else {"msg": "Invalid request payload."}
    loc = ".".join(str(x) for x in first.get("loc", []))
    msg = f"{loc}: {first.get('msg', 'Invalid request')}" if loc else str(first.get("msg", "Invalid request"))
    return _error_json("unsupported", msg, 400)


@app.exception_handler(Exception)
async def unhandled_error_handler(_: Request, exc: Exception) -> JSONResponse:
    return _error_json("internal", f"Internal server error: {type(exc).__name__}", 500)


def _check_contract(contract: str) -> None:
    if contract != CONTRACT_VERSION:
        raise ContractError(
            "unsupported",
            f"Unsupported contract '{contract}'. Expected '{CONTRACT_VERSION}'.",
            status_code=400,
        )


def _safe_normalize_url(url: str) -> str:
    try:
        return normalize_url(url)
    except ValueError as exc:
        raise ContractError("unsupported", str(exc), status_code=400) from exc


def _account_cache_scope(account: AccountCredentials | None) -> str:
    if not account or not (account.username or account.cookie):
        return ""
    material = f"{account.username}|{account.cookie}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


def _origin(url: str) -> tuple[str, str]:
    p = urlparse(url)
    return p.scheme.lower(), p.netloc.lower()


def _json_byte_size(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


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
    if any(k in hay for k in ("10-k", "balance sheet", "financial", "sec.gov", "investor")):
        return "finance"
    if any(k in hay for k in ("/pricing", "pricing plan", "billing tiers", "cost")):
        return "pricing"
    if any(k in hay for k in ("/security", "compliance", "soc 2", "soc2", "encryption", "threat")):
        return "security"
    if any(k in hay for k in ("court", "v. ", "opinion", "statute", "law.justia", "courtlistener", "supremecourt")):
        return "legal"
    if any(k in hay for k in ("/reference", "/api/", "api reference", "rfc", "ietf.org", "iana.org")):
        return "api_reference"
    if any(k in hay for k in ("/docs", "docs.", "documentation", "developer.")):
        return "docs"
    if any(k in hay for k in ("/blog", "medium.com", "dev.to")):
        return "blog"
    return "general"


def score_candidate(
    query: str,
    wanted_role: str | None,
    max_age_days: int | None,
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

    role_norm = (wanted_role or "").strip().lower()
    role_bonus = 0.0
    role_note = f"role={role}"
    if role_norm and role_norm != "any":
        if role == role_norm or role_norm in f"{url} {title} {snippet}".lower():
            role_bonus = 0.15
            role_note = f"matches '{role_norm}'"
        else:
            role_bonus = -0.08
            role_note = f"role '{role}' vs '{role_norm}'"

    fresh_bonus = 0.0
    date_note = "undated"
    dt = parse_iso_date(date_str)
    if dt:
        age_days = max(0, (datetime.now(timezone.utc) - dt).days)
        date_note = f"updated {date_str}"
        if max_age_days is not None:
            fresh_bonus = 0.12 if age_days <= max_age_days else -0.15
        elif age_days <= 180:
            fresh_bonus = 0.08
    elif max_age_days is not None:
        fresh_bonus = -0.05

    https_bonus = 0.05 if url.startswith("https://") else -0.02
    trust = round(min(1.0, max(0.0, 0.35 * lexical + authority + role_bonus + fresh_bonus + https_bonus + 0.20)), 2)

    match_note = f"matches {', '.join(matched[:4])}" if matched else "candidate result"
    why = f"{role_note}; {match_note}; {date_note}."[:300]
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
# Fetcher (origin-scoped auth, never leaks cookies across origins)
# ---------------------------------------------------------------------------

async def _fetch_following_same_origin_auth(
    norm_url: str,
    account: AccountCredentials | None,
) -> httpx.Response:
    target_origin = _origin(norm_url)
    current_url = norm_url
    max_redirects = 5

    async with httpx.AsyncClient(follow_redirects=False, timeout=FETCH_TIMEOUT_SECONDS) as client:
        for _ in range(max_redirects + 1):
            headers = {"User-Agent": USER_AGENT}
            if account and account.cookie and _origin(current_url) == target_origin:
                headers["Cookie"] = account.cookie
            try:
                resp = await client.get(current_url, headers=headers)
            except httpx.HTTPError as exc:
                raise ContractError("internal", f"Failed to fetch URL: {type(exc).__name__}", status_code=502) from exc

            if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
                next_url = urljoin(current_url, resp.headers["location"])
                if not next_url.startswith(("http://", "https://")):
                    break
                current_url = next_url
                continue
            return resp

    raise ContractError("blocked", "Too many redirects while fetching URL.", status_code=502)


async def fetch_and_cache(
    norm_url: str,
    max_age_days: int | None = None,
    account: AccountCredentials | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    scope = _account_cache_scope(account)
    resp = await _fetch_following_same_origin_auth(norm_url, account)
    final_url = normalize_url(str(resp.url))

    if resp.status_code in (401, 403):
        page_warnings = [make_warning("login_required", f"Upstream returned HTTP {resp.status_code}.")]
        if final_url != norm_url:
            page_warnings.append(make_warning("other", f"Redirected to {final_url}"))
        content_hash = hashlib.sha256(b"").hexdigest()[:16]
        save_page_and_slices(norm_url, final_url, final_url, None, page_warnings, 0, content_hash, [], cache_scope=scope)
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

    if resp.status_code == 404:
        page_warnings = [make_warning("not_found", f"Upstream returned HTTP 404 for {final_url}.")]
        content_hash = hashlib.sha256(b"").hexdigest()[:16]
        save_page_and_slices(norm_url, final_url, final_url, None, page_warnings, 0, content_hash, [], cache_scope=scope)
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
        code: ErrorCode = "blocked" if resp.status_code in (429, 451) else "internal"
        raise ContractError(code, f"Upstream returned HTTP {resp.status_code}.", status_code=502)

    html = resp.content.decode("utf-8", errors="replace")
    title, page_date, warnings, total_tokens, slices = slice_html(
        html,
        final_url,
        resp.headers,
        max_age_days=max_age_days,
    )
    if final_url != norm_url:
        warnings.append(make_warning("other", f"Redirected to {final_url}"))

    content_hash = hashlib.sha256(html.encode("utf-8", errors="ignore")).hexdigest()[:16]
    save_page_and_slices(
        norm_url,
        final_url,
        title,
        page_date,
        warnings,
        total_tokens,
        content_hash,
        slices,
        cache_scope=scope,
    )

    page = {
        "url": norm_url,
        "final_url": final_url,
        "title": title,
        "page_date": page_date,
        "warnings": warnings,
        "total_tokens": total_tokens,
    }
    return page, slices


# ---------------------------------------------------------------------------
# The 3 agent-search/1 Endpoints: /find, /inspect, /open
# ---------------------------------------------------------------------------

@app.post("/find", response_model=FindResponse)
async def find(req: FindRequest) -> FindResponse:
    _check_contract(req.contract)
    max_age_days = req.freshness.max_age_days if req.freshness else None

    if req.source and req.source.search_url:
        search_url = _safe_normalize_url(req.source.search_url)
        try:
            candidates = await search_benchmark_source(
                search_url=search_url,
                query=req.query,
                limit=MAX_FIND_RESULTS,
                account=req.account,
                role_classifier=infer_role,
                timeout=FETCH_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            raise ContractError("internal", f"Source search failed: {type(exc).__name__}", status_code=502) from exc
    elif os.getenv("TAVILY_API_KEY", "").strip():
        candidates = await search_tavily(req.query, MAX_FIND_RESULTS, role_classifier=infer_role)
    elif os.getenv("BRAVE_API_KEY", "").strip():
        candidates = await search_brave(req.query, MAX_FIND_RESULTS, role_classifier=infer_role)
    else:
        candidates = search_seed(req.query, MAX_FIND_RESULTS)

    ranked: list[FindResult] = []
    for c in candidates:
        url = str(c.get("url") or "").strip()
        if not url.startswith(("http://", "https://")):
            continue
        title = str(c.get("title") or url).strip()
        snippet = str(c.get("snippet") or "")
        date_str = c.get("date")
        role = str(c.get("role") or infer_role(url, title, snippet))
        trust, why = score_candidate(
            query=req.query,
            wanted_role=req.role,
            max_age_days=max_age_days,
            url=url,
            title=title,
            snippet=snippet,
            date_str=date_str,
            role=role,
        )
        ranked.append(
            FindResult(
                url=url,
                title=title,
                date=date_str,
                trust=trust,
                why=why,
            )
        )

    ranked.sort(key=lambda r: r.trust, reverse=True)
    results = ranked[:MAX_FIND_RESULTS]

    # Enforce 64 KiB reply limit
    while results and _json_byte_size({"results": [r.model_dump() for r in results]}) > MAX_FIND_INSPECT_BYTES:
        results.pop()

    return FindResponse(results=results)


@app.post("/inspect", response_model=InspectResponse)
async def inspect(req: InspectRequest) -> InspectResponse:
    _check_contract(req.contract)
    norm_url = _safe_normalize_url(req.url)
    scope = _account_cache_scope(req.account)

    cached_data = load_cached_page(norm_url, cache_scope=scope)
    if cached_data:
        page, slices = cached_data
    else:
        page, slices = await fetch_and_cache(norm_url, account=req.account)

    scored = [
        (
            score_slice(req.query, s["heading_path"], s["search_text"]),
            OutlineItem(
                slice_id=s["slice_id"][:200],
                kind=s["kind"],
                title=s["title"],
                tokens=max(0, int(s["tokens"])),
            ),
        )
        for s in slices
    ]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    outline = [item for _, item in scored[:MAX_OUTLINE_SLICES]]
    warnings = [WarningItem(**w) for w in page["warnings"]]

    # Enforce 64 KiB reply limit
    while outline and _json_byte_size({
        "outline": [o.model_dump() for o in outline],
        "warnings": [w.model_dump() for w in warnings],
    }) > MAX_FIND_INSPECT_BYTES:
        outline.pop()

    return InspectResponse(outline=outline, warnings=warnings)


@app.post("/open", response_model=OpenResponse)
async def open_slice(req: OpenRequest) -> OpenResponse:
    _check_contract(req.contract)
    norm_url = _safe_normalize_url(req.url)
    scope = _account_cache_scope(req.account)
    target_id = req.slice_id.strip()

    single = load_single_slice(norm_url, target_id, cache_scope=scope)
    if single:
        page, match = single
    else:
        # Refresh once if page isn't cached yet
        cached_data = load_cached_page(norm_url, cache_scope=scope)
        if cached_data:
            page, slices = cached_data
        else:
            page, slices = await fetch_and_cache(norm_url, account=req.account)
        match = next((s for s in slices if s["slice_id"] == target_id), None)

    if not match:
        raise ContractError("not_found", "No such slice.", status_code=404)

    content = str(match["content"])
    warnings = [WarningItem(**w) for w in page["warnings"]]

    # Enforce 256 KiB reply limit by truncating content cleanly if needed
    envelope_bytes = _json_byte_size({
        "slice_id": match["slice_id"],
        "kind": match["kind"],
        "content": "",
        "date": page["page_date"],
        "warnings": [w.model_dump() for w in warnings],
    })
    max_content_bytes = MAX_OPEN_BYTES - envelope_bytes - 1024
    if len(content.encode("utf-8")) > max_content_bytes:
        encoded = content.encode("utf-8")[: max(0, max_content_bytes)]
        content = encoded.decode("utf-8", errors="ignore")
        warnings.append(WarningItem(code="partial", detail="Slice content truncated to fit 256 KiB response limit."))

    return OpenResponse(
        slice_id=match["slice_id"],
        kind=match["kind"],
        content=content,
        date=page["page_date"],
        warnings=warnings,
    )
