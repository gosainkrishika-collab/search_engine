from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup, NavigableString, Tag

from app.store import normalize_url

# Optional quote/dash normalization for cleaner agent text
_TEXT_TRANSLATION = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u00a0": " ",
})

NOISE_TAGS = ("script", "style", "noscript", "nav", "footer", "aside")

PAYWALL_PHRASES = (
    "subscribe to continue reading",
    "sign in to view",
    "enable cookies and reload",
)

DEPRECATED_PHRASES = (
    "deprecated",
    "no longer maintained",
    "legacy documentation",
)


# ---------------------------------------------------------------------------
# Text & Date Helpers
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    normalized = (text or "").translate(_TEXT_TRANSLATION)
    return re.sub(r"\s+", " ", normalized).strip()


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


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
    m = re.search(
        r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?",
        s,
    )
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


def extract_page_date(soup: BeautifulSoup, headers: Mapping[str, str]) -> str | None:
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

    # 4. HTTP Last-Modified header (fallback; case-insensitive lookup)
    lm = headers.get("last-modified") or headers.get("Last-Modified")
    if lm:
        try:
            dt = parsedate_to_datetime(lm)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).date().isoformat()
        except (TypeError, ValueError):
            pass

    return None


# ---------------------------------------------------------------------------
# Table & Chart Extractors
# ---------------------------------------------------------------------------

def _md_cell(value: str) -> str:
    return value.replace("|", "\\|")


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
        "| " + " | ".join(_md_cell(h) for h in headers) + " |",
        "| " + " | ".join(["---"] * col_count) + " |",
    ]
    for r in rows[:200]:
        md_lines.append("| " + " | ".join(_md_cell(cell) for cell in r) + " |")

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


# ---------------------------------------------------------------------------
# Main HTML Slicer + Warning Detector
# ---------------------------------------------------------------------------

def slice_html(
    html: str,
    final_url: str,
    headers: Mapping[str, str],
    freshness: str = "any",
) -> tuple[str, str | None, list[str], int, list[dict[str, Any]]]:
    soup = BeautifulSoup(html, "html.parser")
    warnings: list[str] = []

    title = clean_text(soup.title.get_text(" ", strip=True)) if soup.title else final_url
    page_date = extract_page_date(soup, headers)

    # Canonical check (skip malformed or non-http canonical tags safely)
    canonical = soup.find("link", attrs={"rel": "canonical"})
    if canonical and canonical.get("href"):
        try:
            canon_abs = normalize_url(urljoin(final_url, str(canonical["href"])))
            if urlparse(canon_abs).path != urlparse(final_url).path:
                warnings.append("canonical_mismatch")
        except Exception:
            pass

    # Remove non-content noise before slicing
    for tag in soup.find_all(list(NOISE_TAGS)):
        tag.decompose()

    root = soup.find("main") or soup.find("article") or soup.body or soup
    raw_visible = clean_text(root.get_text(" ", strip=True))
    total_tokens = estimate_tokens(raw_visible)

    # Page-level warnings
    if len(raw_visible) < 200 and (
        'id="root"' in html or 'id="__next"' in html or "<script" in html.lower()
    ):
        warnings.append("js_shell")

    lower_text = raw_visible.lower()
    if any(p in lower_text for p in PAYWALL_PHRASES):
        warnings.append("paywall_or_login")
    if any(p in lower_text[:1500] for p in DEPRECATED_PHRASES):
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
            if isinstance(child, NavigableString) or not isinstance(child, Tag):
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
                    slices.append({
                        "slice_id": f"t{tbl_i}",
                        "type": "table",
                        "heading": f"Table: {current_heading}",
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
                txt = (
                    child.get_text("\n", strip=True)
                    if name == "pre"
                    else clean_text(child.get_text(" ", strip=True))
                )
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