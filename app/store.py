from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from fastapi import HTTPException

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
# URL Helpers
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Row Conversion Helpers
# ---------------------------------------------------------------------------

def _row_to_page(row: sqlite3.Row) -> dict[str, Any]:
    page = dict(row)
    page["warnings"] = json.loads(page.pop("warnings_json"))
    return page


def _row_to_slice(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["type"] = d.pop("slice_type")
    d["rows"] = d.pop("row_count")
    d["content"] = json.loads(d.pop("content_json"))
    return d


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
    warnings: list[str],
    total_tokens: int,
    content_hash: str,
    slices: list[dict[str, Any]] | list[SliceRecord],
) -> None:
    url_h = hash_url(norm_url)
    now_ts = datetime.now(timezone.utc).timestamp()
    slice_dicts = [_slice_to_dict(s) for s in slices]

    with _connect() as conn:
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
                for s in slice_dicts
            ],
        )


def load_cached_page(norm_url: str) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    url_h = hash_url(norm_url)
    now_ts = datetime.now(timezone.utc).timestamp()

    with _connect() as conn:
        page_row = conn.execute("SELECT * FROM pages WHERE url_hash = ?", (url_h,)).fetchone()
        if not page_row or (now_ts - page_row["fetched_at"]) > CACHE_TTL_SECONDS:
            return None
        slice_rows = conn.execute(
            "SELECT * FROM slices WHERE url_hash = ? ORDER BY rowid ASC",
            (url_h,),
        ).fetchall()

    return _row_to_page(page_row), [_row_to_slice(r) for r in slice_rows]


def load_single_slice(norm_url: str, slice_id: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Fast 1-row lookup for /open when you don't want to load every slice."""
    url_h = hash_url(norm_url)
    now_ts = datetime.now(timezone.utc).timestamp()

    with _connect() as conn:
        page_row = conn.execute("SELECT * FROM pages WHERE url_hash = ?", (url_h,)).fetchone()
        if not page_row or (now_ts - page_row["fetched_at"]) > CACHE_TTL_SECONDS:
            return None
        slice_row = conn.execute(
            "SELECT * FROM slices WHERE url_hash = ? AND slice_id = ?",
            (url_h, slice_id.strip()),
        ).fetchone()

    if not slice_row:
        return None
    return _row_to_page(page_row), _row_to_slice(slice_row)


def delete_cached_page(norm_url: str) -> None:
    url_h = hash_url(norm_url)
    with _connect() as conn:
        conn.execute("DELETE FROM pages WHERE url_hash = ?", (url_h,))