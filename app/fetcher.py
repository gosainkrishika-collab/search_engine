"""Async HTTP fetcher with URL safety checks, warning detection, and caching.

Designed as a drop-in replacement for the inline ``fetch_and_cache`` helper in
``app/main.py``. Reuses ``app.store`` for URL normalization/caching and
``app.slicer.slice_html`` for slicing and page-level warnings.
"""

from __future__ import annotations

import hashlib
import ipaddress
import os
import re
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from fastapi import HTTPException

from app.slicer import slice_html
from app.store import normalize_url, save_page_and_slices

USER_AGENT = "AgentSearchEngine/0.1 (+https://hacktheflame.local)"
DEFAULT_TIMEOUT = float(os.getenv("FETCH_TIMEOUT_SECONDS", "15.0"))
MAX_BYTES = int(os.getenv("FETCH_MAX_BYTES", str(3 * 1024 * 1024)))  # 3 MB
MAX_REDIRECTS = 5

_REDIRECT_STATUSES = {301, 302, 303, 307, 308}
_BOT_BLOCK_RE = re.compile(
    r"(just a moment\.\.\.|cf-browser-verification|attention required! \| cloudflare"
    r"|verify you are human|enable javascript and cookies to continue)",
    re.IGNORECASE,
)


def is_safe_url(url: str, *, allow_private: bool = False) -> tuple[bool, str | None]:
    """Validate scheme and block loopback/private IP literals unless allowed."""
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() not in ("http", "https"):
        return False, f"Only http/https URLs are supported (got '{parsed.scheme or 'none'}')."

    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        return False, "URL is missing a hostname."

    if not allow_private:
        if hostname == "localhost" or hostname.endswith(".local"):
            return False, f"Blocked private host: {hostname}"
        try:
            ip = ipaddress.ip_address(hostname)
        except ValueError:
            ip = None
        if ip is not None and (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            return False, f"Blocked private IP address: {hostname}"

    return True, None


def _is_html_content_type(content_type: str) -> bool:
    base = content_type.split(";", 1)[0].strip().lower()
    return base in ("", "text/html", "application/xhtml+xml")


def _build_empty_page(
    norm_url: str,
    final_url: str,
    warnings: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    deduped = list(dict.fromkeys(warnings))
    content_hash = hashlib.sha256(b"").hexdigest()[:16]
    save_page_and_slices(norm_url, final_url, final_url, None, deduped, 0, content_hash, [])
    page = {
        "url": norm_url,
        "final_url": final_url,
        "title": final_url,
        "page_date": None,
        "warnings": deduped,
        "total_tokens": 0,
    }
    return page, []


async def fetch_page(
    url: str,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    max_bytes: int = MAX_BYTES,
    max_redirects: int = MAX_REDIRECTS,
    allow_private: bool = False,
    client: httpx.AsyncClient | None = None,
) -> tuple[str, int, dict[str, str], bytes, bool]:
    """Safely fetch ``url`` with redirect validation and a streaming size cap.

    Returns ``(final_url, status_code, headers, raw_bytes, truncated)``.
    """
    current_url = normalize_url(url)
    safe, reason = is_safe_url(current_url, allow_private=allow_private)
    if not safe:
        raise HTTPException(status_code=400, detail=reason or "Unsafe URL.")

    owns_client = client is None
    active_client = client or httpx.AsyncClient(
        follow_redirects=False,
        timeout=timeout,
        headers={"User-Agent": USER_AGENT},
    )

    try:
        for hop in range(max_redirects + 1):
            try:
                async with active_client.stream(
                    "GET",
                    current_url,
                    headers={"User-Agent": USER_AGENT},
                    follow_redirects=False,
                ) as resp:
                    if resp.status_code in _REDIRECT_STATUSES:
                        location = resp.headers.get("location")
                        if not location:
                            raise HTTPException(
                                status_code=502,
                                detail=f"Redirect HTTP {resp.status_code} missing Location header.",
                            )
                        if hop >= max_redirects:
                            raise HTTPException(
                                status_code=502,
                                detail=f"Exceeded max redirects ({max_redirects}).",
                            )
                        next_url = normalize_url(urljoin(current_url, location))
                        hop_safe, hop_reason = is_safe_url(next_url, allow_private=allow_private)
                        if not hop_safe:
                            raise HTTPException(
                                status_code=400,
                                detail=f"Unsafe redirect blocked: {hop_reason}",
                            )
                        current_url = next_url
                        continue

                    chunks: list[bytes] = []
                    total = 0
                    truncated = False
                    async for chunk in resp.aiter_bytes():
                        if total + len(chunk) > max_bytes:
                            remaining = max_bytes - total
                            if remaining > 0:
                                chunks.append(chunk[:remaining])
                                total += remaining
                            truncated = True
                            break
                        chunks.append(chunk)
                        total += len(chunk)

                    headers = {k.lower(): v for k, v in resp.headers.items()}
                    return current_url, resp.status_code, headers, b"".join(chunks), truncated
            except httpx.HTTPError as exc:
                raise HTTPException(status_code=502, detail=f"Failed to fetch URL: {exc}") from exc

        raise HTTPException(status_code=502, detail=f"Exceeded max redirects ({max_redirects}).")
    finally:
        if owns_client:
            await active_client.aclose()


async def fetch_and_cache(
    norm_url: str,
    freshness: str = "any",
    *,
    allow_private: bool = False,
    client: httpx.AsyncClient | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Fetch, validate, slice, and cache a page for ``/inspect`` and ``/open``.

    Matches the exact signature and return contract of ``app/main.py``.
    """
    canon_url = normalize_url(norm_url)
    final_url, status_code, headers, raw_bytes, truncated = await fetch_page(
        canon_url,
        allow_private=allow_private,
        client=client,
    )

    if status_code in (401, 403):
        page_warnings = ["paywall_or_login"]
        if final_url != canon_url:
            page_warnings.append("redirected")
        return _build_empty_page(canon_url, final_url, page_warnings)

    if status_code >= 400:
        raise HTTPException(status_code=502, detail=f"Upstream returned HTTP {status_code}")

    content_type = headers.get("content-type", "")
    if not _is_html_content_type(content_type):
        page_warnings = ["non_html_content"]
        if final_url != canon_url:
            page_warnings.append("redirected")
        return _build_empty_page(canon_url, final_url, page_warnings)

    # Decode explicitly as UTF-8 to avoid smart-quote mojibake (e.g. "âs", "âre")
    html = raw_bytes.decode("utf-8", errors="replace")
    title, page_date, warnings, total_tokens, slices = slice_html(
        html, final_url, headers, freshness
    )

    if final_url != canon_url and "redirected" not in warnings:
        warnings.append("redirected")
    if truncated and "truncated_body" not in warnings:
        warnings.append("truncated_body")
    if _BOT_BLOCK_RE.search(html[:6000]) and "bot_protection" not in warnings:
        warnings.append("bot_protection")

    content_hash = hashlib.sha256(html.encode("utf-8", errors="ignore")).hexdigest()[:16]
    save_page_and_slices(
        canon_url, final_url, title, page_date, warnings, total_tokens, content_hash, slices
    )

    page = {
        "url": canon_url,
        "final_url": final_url,
        "title": title,
        "page_date": page_date,
        "warnings": warnings,
        "total_tokens": total_tokens,
    }
    return page, slices
