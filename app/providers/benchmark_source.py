from __future__ import annotations

from collections.abc import Callable
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from app.models import AccountCredentials
from app.slicer import clean_text, parse_iso_date


def _origin(url: str) -> tuple[str, str]:
    p = urlparse(url)
    return p.scheme.lower(), p.netloc.lower()


def _build_auth_headers(search_url: str, account: AccountCredentials | None) -> dict[str, str]:
    headers: dict[str, str] = {"Accept": "application/json, text/html;q=0.9, */*;q=0.8"}
    if account and account.cookie:
        # Only attach cookie to the exact origin of the requested search_url
        headers["Cookie"] = account.cookie
    return headers


def _extract_json_candidates(
    data: Any,
    base_url: str,
    role_classifier: Callable[[str, str, str], str] | None,
) -> list[dict[str, Any]]:
    raw_items: list[Any]
    if isinstance(data, list):
        raw_items = data
    elif isinstance(data, dict):
        for key in ("results", "items", "hits", "documents", "pages"):
            if isinstance(data.get(key), list):
                raw_items = data[key]
                break
        else:
            raw_items = []
    else:
        raw_items = []

    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in raw_items:
        if not isinstance(r, dict):
            continue
        raw_url = str(r.get("url") or r.get("href") or r.get("link") or "").strip()
        if not raw_url:
            continue
        full_url = urljoin(base_url, raw_url)
        if not full_url.startswith(("http://", "https://")) or full_url in seen:
            continue
        seen.add(full_url)
        title = clean_text(str(r.get("title") or r.get("name") or full_url))
        snippet = clean_text(str(r.get("snippet") or r.get("description") or r.get("content") or r.get("summary") or ""))
        raw_date = r.get("date") or r.get("published_date") or r.get("updated_at")
        dt = parse_iso_date(str(raw_date)) if raw_date else None
        role = str(r.get("role")) if r.get("role") else (role_classifier(full_url, title, snippet) if role_classifier else None)
        items.append({
            "url": full_url,
            "title": title,
            "snippet": snippet,
            "date": dt.date().isoformat() if dt else None,
            "role": role,
        })
    return items


def _extract_html_candidates(
    html: str,
    base_url: str,
    role_classifier: Callable[[str, str, str], str] | None,
) -> list[dict[str, Any]]:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all(["script", "style", "noscript", "nav", "footer"]):
        tag.decompose()

    root = soup.find("main") or soup.find("article") or soup.body or soup
    base_origin = _origin(base_url)

    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for a in root.find_all("a", href=True):
        href = str(a["href"]).strip()
        if not href or href.startswith(("#", "javascript:", "mailto:")):
            continue
        full_url = urljoin(base_url, href)
        if not full_url.startswith(("http://", "https://")):
            continue
        # Prefer same-origin links on benchmark test sites
        if _origin(full_url) != base_origin:
            continue
        if full_url in seen:
            continue
        title = clean_text(a.get_text(" ", strip=True))
        if not title or len(title) < 2:
            continue
        seen.add(full_url)
        parent = a.parent
        snippet = ""
        if parent:
            snippet = clean_text(parent.get_text(" ", strip=True))
            if snippet == title and parent.parent:
                snippet = clean_text(parent.parent.get_text(" ", strip=True))
        snippet = snippet[:300]
        role = role_classifier(full_url, title, snippet) if role_classifier else None
        items.append({
            "url": full_url,
            "title": title,
            "snippet": snippet,
            "date": None,
            "role": role,
        })
    return items


async def search_benchmark_source(
    search_url: str,
    query: str,
    limit: int = 10,
    account: AccountCredentials | None = None,
    role_classifier: Callable[[str, str, str], str] | None = None,
    timeout: float = 15.0,
) -> list[dict[str, Any]]:
    """
    Search a benchmark test site via req.source.search_url (JSON or HTML).
    Never logs credentials and sends cookies strictly to search_url's origin.
    """
    headers = _build_auth_headers(search_url, account)
    async with httpx.AsyncClient(
        follow_redirects=False,
        timeout=timeout,
        headers=headers,
    ) as client:
        resp = await client.get(search_url, params={"q": query})
        if resp.status_code == 405:
            resp = await client.post(search_url, json={"query": query})
        # Handle single relative redirect on same origin if server redirects /search -> /search?...
        if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
            next_url = urljoin(search_url, resp.headers["location"])
            if _origin(next_url) == _origin(search_url):
                resp = await client.get(next_url)

    if resp.status_code >= 400:
        raise RuntimeError(f"Benchmark source returned HTTP {resp.status_code}")

    content_type = resp.headers.get("content-type", "").lower()
    if "application/json" in content_type or resp.text.lstrip().startswith(("{", "[")):
        try:
            data = resp.json()
            return _extract_json_candidates(data, str(resp.url), role_classifier)[: max(limit * 2, 20)]
        except ValueError:
            pass

    html = resp.content.decode("utf-8", errors="replace")
    return _extract_html_candidates(html, str(resp.url), role_classifier)[: max(limit * 2, 20)]
