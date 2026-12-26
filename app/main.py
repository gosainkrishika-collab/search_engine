from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

import httpx
from bs4 import BeautifulSoup, NavigableString, Tag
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

DB_PATH = os.getenv("SEARCH_CACHE_DB", "search_cache.db")
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "3600"))
BRAVE_API_KEY = os.getenv("BRAVE_API_KEY", "").strip()
USER_AGENT = "AgentSearchEngine/0.1 (+https://hacktheflame.local)"

STOPWORDS = {
    "the", "a", "an", "and", "or", "for", "of", "to", "in", "on", "with",
    "by", "is", "are", "was", "were", "be", "as", "at", "from", "that", "this",
    "how", "what", "when", "where", "which", "who", "why", "do", "does",
}

TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "gclid", "fbclid", "ref",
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
# SQLite Slice Cache
# ---------------------------------------------------------------------------

def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pages (
                url_hash TEXT PRIMARY KEY,
                url TEXT NOT NULL,
                final_url TEXT NOT NULL,
                title TEXT NOT NULL,
                page_date TEXT,
                warnings_json TEXT NOT NULL,
                total_tokens INTEGER NOT NULL,
                content_hash TEXT NOT NULL,
                fetched_at REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS slices (
                url_hash TEXT NOT NULL,
                slice_id TEXT NOT NULL,
                slice_type TEXT NOT NULL,
                heading TEXT NOT NULL,
                heading_path TEXT NOT NULL,
                est_tokens INTEGER NOT NULL,
                row_count INTEGER,
                search_text TEXT NOT NULL,
                content_json TEXT NOT NULL,
                PRIMARY KEY (url_hash, slice_id),
                FOREIGN KEY (url_hash) REFERENCES pages(url_hash) ON DELETE CASCADE
            )
            """
        )


init_db()


def normalize_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise HTTPException(status_code=400, detail="Only http/https URLs are supported.")
    query_pairs = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if k.lower() not in TRACKING_PARAMS
    ]
    return urlunparse((
        parsed.scheme.lower(),
        parsed.netloc.lower(),
        parsed.path or "/",
        parsed.params,
        urlencode(query_pairs),
        "",  # drop fragment so caching stays consistent
    ))


def hash_url(url: str) -> str:
    return hashlib.sha256(normalize_url(url).encode("utf-8")).hexdigest()[:24]


def save_page_and_slices(
    norm_url: str,
    final_url: str,
    title: str,
    page_date: str | None,
    warnings: list[str],
    total_tokens: int,
    content_hash: str,
    slices: list[dict[str, Any]],
) -> None:
    url_h = hash_url(norm_url)
    now_ts = datetime.now(timezone.utc).timestamp()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM slices WHERE url_hash = ?", (url_h,))
        conn.execute(
            """
            INSERT OR REPLACE INTO pages
            (url_hash, url, final_url, title, page_date, warnings_json, total_tokens, content_hash, fetched_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                url_h,
                norm_url,
                final_url,
                title,
                page_date,
                json.dumps(warnings),
                total_tokens,
                content_hash,
                now_ts,
            ),
        )
        conn.executemany(
            """
            INSERT INTO slices
            (url_hash, slice_id, slice_type, heading, heading_path, est_tokens, row_count, search_text, content_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    url_h,
                    s["slice_id"],
                    s["type"],
                    s["heading"],
                    s["heading_path"],
                    s["est_tokens"],
                    s.get("rows"),
                    s["search_text"],
                    json.dumps(s["content"]),
                )
                for s in slices
            ],
        )


def load_cached_page(norm_url: str) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    url_h = hash_url(norm_url)
    now_ts = datetime.now(timezone.utc).timestamp()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        page_row = conn.execute("SELECT * FROM pages WHERE url_hash = ?", (url_h,)).fetchone()
        if not page_row or (now_ts - page_row["fetched_at"]) > CACHE_TTL_SECONDS:
            return None
        slice_rows = conn.execute(
            "SELECT * FROM slices WHERE url_hash = ? ORDER BY rowid ASC",
            (url_h,),
        ).fetchall()
    page = dict(page_row)
    page["warnings"] = json.loads(page.pop("warnings_json"))
    slices = []
    for r in slice_rows:
        d = dict(r)
        d["type"] = d.pop("slice_type")
        d["rows"] = d.pop("row_count")
        d["content"] = json.loads(d.pop("content_json"))
        slices.append(d)
    return page, slices


# ---------------------------------------------------------------------------
# Text, Date, Role & Scoring Helpers
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


def tokenize(text: str) -> list[str]:
    return [
        t for t in re.findall(r"[a-z0-9_]+", text.lower())
        if len(t) > 1 and t not in STOPWORDS
    ]


def parse_freshness_days(freshness: str) -> int | None:
    f = freshness.strip().lower()
    if f in ("", "any", "all"):
        return None
    m = re.fullmatch(r"(\d+)\s*([dmy])", f)
    if not m:
        return None
    value, unit = int(m.group(1)), m.group(2)
    return value * {"d": 1, "m": 30, "y": 365}[unit]


def parse_iso_date(raw: str | None) -> datetime | None:
    if not raw:
        return None
    s = raw.strip()
    m = re.search(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?", s)
    if not m:
        return None
    candidate = m.group(0).replace(" ", "T")
    if candidate.endswith("Z"):
        candidate = candidate[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(candidate)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def extract_page_date(soup: BeautifulSoup, headers: httpx.Headers) -> str | None:
    # 1. JSON-LD
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        try:
            data = json.loads(script.string or "")
        except (ValueError, TypeError):
            continue
        nodes = data if isinstance(data, list) else [data]
        for node in nodes:
            if not isinstance(node, dict):
                continue
            graph = node.get("@graph")
            candidates = graph if isinstance(graph, list) else [node]
            for item in candidates:
                if not isinstance(item, dict):
                    continue
                for key in ("dateModified", "datePublished", "dateCreated"):
                    dt = parse_iso_date(str(item.get(key) or ""))
                    if dt:
                        return dt.date().isoformat()

    # 2. Meta tags
    meta_keys = (
        ("property", "article:modified_time"),
        ("property", "og:updated_time"),
        ("property", "article:published_time"),
        ("name", "last-modified"),
        ("name", "date"),
        ("name", "pubdate"),
    )
    for attr, key in meta_keys:
        tag = soup.find("meta", attrs={attr: key})
        if tag and tag.get("content"):
            dt = parse_iso_date(str(tag["content"]))
            if dt:
                return dt.date().isoformat()

    # 3. <time datetime="...">
    for t in soup.find_all("time"):
        dt = parse_iso_date(t.get("datetime") or t.get_text(" ", strip=True))
        if dt:
            return dt.date().isoformat()

    # 4. HTTP Last-Modified header (fallback)
    lm = headers.get("last-modified")
    if lm:
        try:
            from email.utils import parsedate_to_datetime
            dt = parsedate_to_datetime(lm)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).date().isoformat()
        except (TypeError, ValueError):
            pass

    return None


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
# Fetcher, Warning Detector & DOM Slicer
# ---------------------------------------------------------------------------

def table_to_content(table: Tag) -> tuple[dict[str, Any], int, str]:
    rows_raw: list[list[str]] = []
    headers: list[str] = []

    for tr in table.find_all("tr"):
        cells = tr.find_all(["th", "td"])
        if not cells:
            continue
        values = [clean_text(c.get_text(" ", strip=True)) for c in cells]
        if not any(values):
            continue
        if not headers and tr.find("th") and not tr.find("td"):
            headers = values
        else:
            rows_raw.append(values)

    if not headers and rows_raw:
        headers = rows_raw.pop(0)

    col_count = max([len(headers)] + [len(r) for r in rows_raw], default=0)
    if col_count == 0:
        return {"headers": [], "rows": [], "markdown": ""}, 0, ""

    headers = headers + [""] * (col_count - len(headers))
    rows = [r + [""] * (col_count - len(r)) for r in rows_raw]

    md_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * col_count) + " |",
    ]
    for r in rows[:200]:
        md_lines.append("| " + " | ".join(r) + " |")

    flat_text = " ".join(headers + [cell for r in rows for cell in r])
    return (
        {"headers": headers, "rows": rows[:200], "markdown": "\n".join(md_lines)},
        len(rows),
        flat_text,
    )


def chart_to_content(el: Tag, warnings: list[str]) -> tuple[dict[str, Any], str] | None:
    caption = ""
    alt_texts: list[str] = []
    svg_labels: list[str] = []

    if el.name == "figure":
        fc = el.find("figcaption")
        if fc:
            caption = clean_text(fc.get_text(" ", strip=True))
    for img in el.find_all("img"):
        alt = clean_text(str(img.get("alt") or ""))
        if alt:
            alt_texts.append(alt)
    if el.name == "img":
        alt = clean_text(str(el.get("alt") or ""))
        if alt:
            alt_texts.append(alt)

    svgs = [el] if el.name == "svg" else el.find_all("svg")
    for svg in svgs:
        title_tag = svg.find("title")
        if title_tag:
            svg_labels.append(clean_text(title_tag.get_text(" ", strip=True)))
        for txt in svg.find_all("text"):
            val = clean_text(txt.get_text(" ", strip=True))
            if val:
                svg_labels.append(val)

    aria = clean_text(str(el.get("aria-label") or ""))
    has_canvas = el.name == "canvas" or bool(el.find("canvas"))
    # Skip decorative/empty inline SVGs (icons)
    if el.name == "svg" and not (aria or svg_labels):
        return None
    if not (caption or alt_texts or svg_labels or aria or has_canvas):
        return None

    if has_canvas or (alt_texts and not svg_labels):
        if "image_only_chart" not in warnings:
            warnings.append("image_only_chart")

    payload = {
        "caption": caption or aria or (alt_texts[0] if alt_texts else "Chart/Figure"),
        "alt_texts": alt_texts,
        "labels": svg_labels[:100],
        "has_canvas": has_canvas,
    }
    search_text = " ".join([payload["caption"], *alt_texts, *svg_labels[:100]])
    return payload, search_text


def slice_html(
    html: str,
    final_url: str,
    headers: httpx.Headers,
    freshness: str,
) -> tuple[str, str | None, list[str], int, list[dict[str, Any]]]:
    soup = BeautifulSoup(html, "html.parser")
    warnings: list[str] = []

    title = clean_text(soup.title.get_text(" ", strip=True)) if soup.title else final_url
    page_date = extract_page_date(soup, headers)

    # Canonical check
    canonical = soup.find("link", attrs={"rel": "canonical"})
    if canonical and canonical.get("href"):
        canon_abs = normalize_url(urljoin(final_url, str(canonical["href"])))
        if urlparse(canon_abs).path != urlparse(final_url).path:
            warnings.append("canonical_mismatch")

    # Remove non-content noise before slicing
    for tag in soup.find_all(["script", "style", "noscript", "nav", "footer", "aside"]):
        tag.decompose()

    root = soup.find("main") or soup.find("article") or soup.body or soup
    raw_visible = clean_text(root.get_text(" ", strip=True))
    total_tokens = estimate_tokens(raw_visible)

    # Page-level warnings
    if len(raw_visible) < 200 and ('id="root"' in html or 'id="__next"' in html or "<script" in html.lower()):
        warnings.append("js_shell")
    lower_text = raw_visible.lower()
    if any(p in lower_text for p in ("subscribe to continue reading", "sign in to view", "enable cookies and reload")):
        warnings.append("paywall_or_login")
    if any(p in lower_text[:1500] for p in ("deprecated", "no longer maintained", "legacy documentation")):
        warnings.append("deprecated")
    if not page_date:
        warnings.append("undated")
    else:
        max_days = parse_freshness_days(freshness)
        dt = parse_iso_date(page_date)
        if max_days is not None and dt and (datetime.now(timezone.utc) - dt).days > max_days:
            warnings.append("stale")

    # Walk content elements in reading order to build stable slices
    slices: list[dict[str, Any]] = []
    heading_stack: list[tuple[int, str]] = []
    current_heading = title or "Overview"
    current_lines: list[str] = []
    sec_i = 0
    tbl_i = 0
    cht_i = 0

    def current_path() -> str:
        return " > ".join(h for _, h in heading_stack) or current_heading

    def flush_section() -> None:
        nonlocal sec_i, current_lines
        body = "\n\n".join(ln for ln in current_lines if ln).strip()
        current_lines = []
        if not body:
            return
        sec_i += 1
        hp = current_path()
        slices.append({
            "slice_id": f"s{sec_i}",
            "type": "section",
            "heading": current_heading,
            "heading_path": hp,
            "est_tokens": estimate_tokens(body),
            "rows": None,
            "search_text": f"{hp} {body}",
            "content": {"markdown": f"## {hp}\n\n{body}"},
        })

    def walk(node: Tag) -> None:
        nonlocal current_heading, tbl_i, cht_i
        for child in node.children:
            if isinstance(child, NavigableString):
                continue
            if not isinstance(child, Tag):
                continue
            name = child.name.lower()

            if name in ("h1", "h2", "h3", "h4"):
                txt = clean_text(child.get_text(" ", strip=True))
                if not txt:
                    continue
                flush_section()
                level = int(name[1])
                heading_stack[:] = [(lv, h) for lv, h in heading_stack if lv < level]
                heading_stack.append((level, txt))
                current_heading = txt

            elif name == "table":
                flush_section()
                content, row_count, flat = table_to_content(child)
                if row_count > 0 or content["headers"]:
                    tbl_i += 1
                    hp = current_path()
                    tbl_title = f"Table: {current_heading}"
                    slices.append({
                        "slice_id": f"t{tbl_i}",
                        "type": "table",
                        "heading": tbl_title,
                        "heading_path": hp,
                        "est_tokens": estimate_tokens(content["markdown"]),
                        "rows": row_count,
                        "search_text": f"{hp} {flat}",
                        "content": content,
                    })

            elif name == "figure" and child.find("table"):
                walk(child)

            elif name in ("figure", "svg", "canvas"):
                chart = chart_to_content(child, warnings)
                if chart:
                    flush_section()
                    payload, flat = chart
                    cht_i += 1
                    hp = current_path()
                    slices.append({
                        "slice_id": f"c{cht_i}",
                        "type": "chart",
                        "heading": payload["caption"][:80],
                        "heading_path": hp,
                        "est_tokens": estimate_tokens(flat),
                        "rows": None,
                        "search_text": f"{hp} {flat}",
                        "content": payload,
                    })

            elif name in ("p", "pre", "blockquote"):
                txt = child.get_text("\n", strip=True) if name == "pre" else clean_text(child.get_text(" ", strip=True))
                if txt:
                    current_lines.append(f"```\n{txt}\n```" if name == "pre" else txt)

            elif name in ("ul", "ol"):
                items = [
                    f"- {clean_text(li.get_text(' ', strip=True))}"
                    for li in child.find_all("li", recursive=False)
                ]
                items = [it for it in items if len(it) > 2]
                if items:
                    current_lines.append("\n".join(items))

            else:
                walk(child)

    walk(root)
    flush_section()

    # Keep warnings deduplicated in order
    warnings = list(dict.fromkeys(warnings))
    return title, page_date, warnings, total_tokens, slices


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

    html = resp.text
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


# ---------------------------------------------------------------------------
# Search Providers
# ---------------------------------------------------------------------------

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
        trust, why = score_candidate(
            query=req.query,
            wanted_role=req.role,
            freshness=req.freshness,
            url=c["url"],
            title=c["title"],
            snippet=c.get("snippet", ""),
            date_str=c.get("date"),
            role=c.get("role") or infer_role(c["url"], c["title"], c.get("snippet", "")),
        )
        ranked.append(
            FindResult(
                url=c["url"],
                title=c["title"],
                date=c.get("date"),
                role=c.get("role") or infer_role(c["url"], c["title"], c.get("snippet", "")),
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