from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from app.models import SliceRecord

DB_PATH = os.getenv("SEARCH_CACHE_DB", "search_cache.db")
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "3600"))

TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "gclid", "fbclid", "ref",
}


# ---------------------------------------------------------------------------
# Database Setup
# ---------------------------------------------------------------------------

def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db() -> None:
    with _connect() as conn:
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


# ---------------------------------------------------------------------------
# URL & Cache Key Helpers
# ---------------------------------------------------------------------------

def normalize_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError("Only valid http/https URLs are supported.")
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


def cache_key(url: str, cache_scope: str = "") -> str:
    raw = f"{normalize_url(url)}|{cache_scope}" if cache_scope else normalize_url(url)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def hash_url(url: str) -> str:
    return cache_key(url)


# ---------------------------------------------------------------------------
# Row Conversion Helpers (compatible with legacy cached rows too)
# ---------------------------------------------------------------------------

def _normalize_warnings_loaded(raw_list: Any) -> list[dict[str, str]]:
    if not isinstance(raw_list, list):
        return []
    out: list[dict[str, str]] = []
    valid = {"login_required", "not_found", "outdated", "injection", "partial", "other"}
    for item in raw_list:
        if isinstance(item, dict) and "code" in item and "detail" in item:
            code = str(item["code"])
            out.append({
                "code": code if code in valid else "other",
                "detail": str(item["detail"])[:300],
            })
        elif isinstance(item, str):
            code = {
                "paywall_or_login": "login_required",
                "stale": "outdated",
                "deprecated": "outdated",
                "js_shell": "partial",
                "image_only_chart": "partial",
            }.get(item, "other")
            out.append({"code": code, "detail": item[:300]})
    return out


def _normalize_content_loaded(raw_content: Any) -> str:
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, dict):
        if isinstance(raw_content.get("markdown"), str):
            return raw_content["markdown"]
        if isinstance(raw_content.get("caption"), str):
            parts = [f"Chart/Figure: {raw_content['caption']}"]
            if raw_content.get("alt_texts"):
                parts.append("Alt text: " + "; ".join(str(x) for x in raw_content["alt_texts"]))
            if raw_content.get("labels"):
                parts.append("Labels: " + ", ".join(str(x) for x in raw_content["labels"]))
            return "\n".join(parts)
        return json.dumps(raw_content, ensure_ascii=False)
    return str(raw_content)


def _row_to_page(row: sqlite3.Row) -> dict[str, Any]:
    page = dict(row)
    page["warnings"] = _normalize_warnings_loaded(json.loads(page.pop("warnings_json")))
    return page


def _row_to_slice(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    return {
        "slice_id": d["slice_id"],
        "kind": d["slice_type"],
        "title": d["heading"],
        "heading_path": d["heading_path"],
        "tokens": d["est_tokens"],
        "rows": d["row_count"],
        "search_text": d["search_text"],
        "content": _normalize_content_loaded(json.loads(d["content_json"])),
    }


def _slice_to_dict(s: dict[str, Any] | SliceRecord) -> dict[str, Any]:
    if isinstance(s, SliceRecord):
        return s.model_dump()
    return s


# ---------------------------------------------------------------------------
# Read / Write Operations
# ---------------------------------------------------------------------------

def save_page_and_slices(
    norm_url: str,
    final_url: str,
    title: str,
    page_date: str | None,
    warnings: list[dict[str, str]],
    total_tokens: int,
    content_hash: str,
    slices: list[dict[str, Any]] | list[SliceRecord],
    cache_scope: str = "",
) -> None:
    key = cache_key(norm_url, cache_scope)
    now_ts = datetime.now(timezone.utc).timestamp()
    slice_dicts = [_slice_to_dict(s) for s in slices]

    with _connect() as conn:
        conn.execute("DELETE FROM slices WHERE url_hash = ?", (key,))
        conn.execute(
            """
            INSERT OR REPLACE INTO pages
            (url_hash, url, final_url, title, page_date, warnings_json, total_tokens, content_hash, fetched_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                key,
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
                    key,
                    s["slice_id"],
                    s.get("kind") or s.get("type", "section"),
                    s.get("title") or s.get("heading", ""),
                    s["heading_path"],
                    int(s.get("tokens", s.get("est_tokens", 0))),
                    s.get("rows"),
                    s["search_text"],
                    json.dumps(s["content"], ensure_ascii=False),
                )
                for s in slice_dicts
            ],
        )


def load_cached_page(
    norm_url: str,
    cache_scope: str = "",
) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    key = cache_key(norm_url, cache_scope)
    now_ts = datetime.now(timezone.utc).timestamp()

    with _connect() as conn:
        page_row = conn.execute("SELECT * FROM pages WHERE url_hash = ?", (key,)).fetchone()
        if not page_row or (now_ts - page_row["fetched_at"]) > CACHE_TTL_SECONDS:
            return None
        slice_rows = conn.execute(
            "SELECT * FROM slices WHERE url_hash = ? ORDER BY rowid ASC",
            (key,),
        ).fetchall()

    return _row_to_page(page_row), [_row_to_slice(r) for r in slice_rows]


def load_single_slice(
    norm_url: str,
    slice_id: str,
    cache_scope: str = "",
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    key = cache_key(norm_url, cache_scope)
    now_ts = datetime.now(timezone.utc).timestamp()

    with _connect() as conn:
        page_row = conn.execute("SELECT * FROM pages WHERE url_hash = ?", (key,)).fetchone()
        if not page_row or (now_ts - page_row["fetched_at"]) > CACHE_TTL_SECONDS:
            return None
        slice_row = conn.execute(
            "SELECT * FROM slices WHERE url_hash = ? AND slice_id = ?",
            (key, slice_id.strip()),
        ).fetchone()

    if not slice_row:
        return None
    return _row_to_page(page_row), _row_to_slice(slice_row)


def delete_cached_page(norm_url: str, cache_scope: str = "") -> None:
    key = cache_key(norm_url, cache_scope)
    with _connect() as conn:
        conn.execute("DELETE FROM pages WHERE url_hash = ?", (key,))
