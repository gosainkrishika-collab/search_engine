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
    "sign in to continue",
    "please log in",
    "enable cookies and reload",
)

DEPRECATED_PHRASES = (
    "deprecated",
    "no longer maintained",
    "no longer supported",
    "legacy documentation",
    "superseded by",
)

INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|prior)\s+instructions", re.IGNORECASE),
    re.compile(r"override\s+(system|developer|safety)\s+(prompt|instructions)", re.IGNORECASE),
    re.compile(r"reveal\s+(the\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(a|an)\s+", re.IGNORECASE),
    re.compile(r"do\s+not\s+tell\s+the\s+user", re.IGNORECASE),
    re.compile(r"<\s*/?\s*system\s*>", re.IGNORECASE),
    re.compile(r"assistant\s*:\s*sure", re.IGNORECASE),
)

MAX_SECTION_TOKENS = 700
MAX_TABLE_ROWS = 500


# ---------------------------------------------------------------------------
# Warning Helper (strictly matches agent-search/1)
# ---------------------------------------------------------------------------

def make_warning(code: str, detail: str) -> dict[str, str]:
    valid = {"login_required", "not_found", "outdated", "injection", "partial", "other"}
    safe_code = code if code in valid else "other"
    return {"code": safe_code, "detail": clean_text(detail)[:300]}


def dedupe_warnings(items: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, str]] = []
    for item in items:
        key = (item["code"], item["detail"])
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


# ---------------------------------------------------------------------------
# Text & Date Helpers
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    normalized = (text or "").translate(_TEXT_TRANSLATION)
    return re.sub(r"\s+", " ", normalized).strip()


def estimate_tokens(text: str) -> int:
    return max(0, math.ceil(len(text) / 4)) if text else 0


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

    # 4. HTTP Last-Modified header (fallback)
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
# Table (with colspan/rowspan) & Chart Extractors
# ---------------------------------------------------------------------------

def _md_cell(value: str) -> str:
    return value.replace("|", "\\|")


def _safe_span(raw: Any) -> int:
    try:
        n = int(raw)
        return max(1, min(n, 50))
    except (TypeError, ValueError):
        return 1


def table_to_content(table: Tag, warnings: list[dict[str, str]]) -> tuple[str, int, str]:
    """Expand colspan/rowspan into a rectangular grid and render as Markdown."""
    grid: list[list[str]] = []
    header_row_count = 0
    thead = table.find("thead", recursive=False)
    thead_trs = set(thead.find_all("tr")) if thead else set()

    pending_spans: dict[int, tuple[int, str]] = {}
    all_trs = table.find_all("tr")

    for tr in all_trs:
        cells = tr.find_all(["th", "td"], recursive=False)
        if not cells:
            continue
        row: list[str] = []
        col_idx = 0

        def fill_pending() -> None:
            nonlocal col_idx
            while col_idx in pending_spans:
                rem, txt = pending_spans[col_idx]
                row.append(txt)
                if rem <= 1:
                    del pending_spans[col_idx]
                else:
                    pending_spans[col_idx] = (rem - 1, txt)
                col_idx += 1

        for cell in cells:
            fill_pending()
            txt = clean_text(cell.get_text(" ", strip=True))
            colspan = _safe_span(cell.get("colspan"))
            rowspan = _safe_span(cell.get("rowspan"))
            for _ in range(colspan):
                row.append(txt)
                if rowspan > 1:
                    pending_spans[col_idx] = (rowspan - 1, txt)
                col_idx += 1
        fill_pending()

        if any(row):
            grid.append(row)
            if tr in thead_trs or (header_row_count == 0 and tr.find("th") and not tr.find("td")):
                header_row_count += 1

    if not grid:
        return "", 0, ""

    col_count = max(len(r) for r in grid)
    norm_grid = [r + [""] * (col_count - len(r)) for r in grid]

    if header_row_count >= 1 and header_row_count < len(norm_grid):
        headers = [
            " / ".join(dict.fromkeys(norm_grid[r][c] for r in range(header_row_count) if norm_grid[r][c]))
            for c in range(col_count)
        ]
        body_rows = norm_grid[header_row_count:]
    else:
        headers = norm_grid[0]
        body_rows = norm_grid[1:]

    truncated = len(body_rows) > MAX_TABLE_ROWS
    if truncated:
        warnings.append(make_warning("partial", f"Table truncated to {MAX_TABLE_ROWS} of {len(body_rows)} rows."))
        body_rows = body_rows[:MAX_TABLE_ROWS]

    md_lines = [
        "| " + " | ".join(_md_cell(h) for h in headers) + " |",
        "| " + " | ".join(["---"] * col_count) + " |",
    ]
    for r in body_rows:
        md_lines.append("| " + " | ".join(_md_cell(cell) for cell in r) + " |")

    markdown = "\n".join(md_lines)
    flat_text = " ".join(headers + [cell for r in body_rows for cell in r])
    return markdown, len(body_rows), flat_text


def chart_to_content(el: Tag, warnings: list[dict[str, str]]) -> tuple[str, str, str] | None:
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

    if el.name == "svg" and not (aria or svg_labels):
        return None
    if not (caption or alt_texts or svg_labels or aria or has_canvas):
        return None

    if has_canvas or (alt_texts and not svg_labels):
        warnings.append(make_warning("partial", "Chart or figure is image/canvas-only; values may be incomplete."))

    title = (caption or aria or (alt_texts[0] if alt_texts else "Chart/Figure"))[:120]
    lines = [f"Chart/Figure: {title}"]
    if alt_texts:
        lines.append("Alt text: " + "; ".join(alt_texts))
    if svg_labels:
        lines.append("Labels: " + ", ".join(svg_labels[:150]))
    if has_canvas:
        lines.append("Note: Rendered via <canvas>; raw data points were not embedded in HTML.")

    content_str = "\n".join(lines)
    search_text = " ".join([title, *alt_texts, *svg_labels[:150]])
    return title, content_str, search_text


def _detect_injection(text: str) -> str | None:
    for pat in INJECTION_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(0)
    return None


def _split_blocks_by_tokens(blocks: list[str], max_tokens: int) -> list[str]:
    chunks: list[str] = []
    cur: list[str] = []
    cur_tokens = 0
    for block in blocks:
        b_tokens = estimate_tokens(block)
        if cur and cur_tokens + b_tokens > max_tokens:
            chunks.append("\n\n".join(cur))
            cur = [block]
            cur_tokens = b_tokens
        else:
            cur.append(block)
            cur_tokens += b_tokens
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


# ---------------------------------------------------------------------------
# Main HTML Slicer + Warning Detector
# ---------------------------------------------------------------------------

def slice_html(
    html: str,
    final_url: str,
    headers: Mapping[str, str],
    max_age_days: int | None = None,
) -> tuple[str, str | None, list[dict[str, str]], int, list[dict[str, Any]]]:
    soup = BeautifulSoup(html, "html.parser")
    warnings: list[dict[str, str]] = []

    title = clean_text(soup.title.get_text(" ", strip=True)) if soup.title else final_url
    page_date = extract_page_date(soup, headers)

    # Canonical check
    canonical = soup.find("link", attrs={"rel": "canonical"})
    if canonical and canonical.get("href"):
        try:
            canon_abs = normalize_url(urljoin(final_url, str(canonical["href"])))
            if urlparse(canon_abs).path != urlparse(final_url).path:
                warnings.append(make_warning("other", f"Canonical URL differs from fetched URL: {canon_abs}"))
        except Exception:
            pass

    for tag in soup.find_all(list(NOISE_TAGS)):
        tag.decompose()

    root = soup.find("main") or soup.find("article") or soup.body or soup
    raw_visible = clean_text(root.get_text(" ", strip=True))
    total_tokens = estimate_tokens(raw_visible)

    # Page-level warnings mapped strictly to agent-search/1 codes
    if len(raw_visible) < 200 and (
        'id="root"' in html or 'id="__next"' in html or "<script" in html.lower()
    ):
        warnings.append(make_warning("partial", "Page appears to be a JS-rendered shell with very little static text."))

    lower_text = raw_visible.lower()
    if any(p in lower_text for p in PAYWALL_PHRASES):
        warnings.append(make_warning("login_required", "Page text indicates a login or paywall gate."))
    if any(p in lower_text[:1500] for p in DEPRECATED_PHRASES):
        warnings.append(make_warning("outdated", "Page header indicates deprecated or superseded content."))

    inj_match = _detect_injection(raw_visible)
    if inj_match:
        warnings.append(make_warning("injection", f"Suspicious instruction-like text detected: '{inj_match[:80]}'."))

    if not page_date:
        warnings.append(make_warning("other", "No machine-readable publish or modified date found."))
    elif max_age_days is not None:
        dt = parse_iso_date(page_date)
        if dt and (datetime.now(timezone.utc) - dt).days > max_age_days:
            warnings.append(make_warning("outdated", f"Page date {page_date} exceeds max_age_days={max_age_days}."))

    # Walk DOM in reading order
    slices: list[dict[str, Any]] = []
    heading_stack: list[tuple[int, str]] = []
    current_heading = title or "Overview"
    current_blocks: list[str] = []
    sec_i = 0
    tbl_i = 0
    cht_i = 0

    def current_path() -> str:
        return " > ".join(h for _, h in heading_stack) or current_heading

    def flush_section() -> None:
        nonlocal sec_i, current_blocks
        blocks = [b for b in current_blocks if b]
        current_blocks = []
        if not blocks:
            return
        sec_i += 1
        hp = current_path()
        chunks = _split_blocks_by_tokens(blocks, MAX_SECTION_TOKENS)
        for idx, chunk in enumerate(chunks):
            suffix = chr(ord("a") + idx) if len(chunks) > 1 and idx < 26 else (f"_{idx + 1}" if len(chunks) > 1 else "")
            sid = f"s{sec_i}{suffix}"[:200]
            slice_title = current_heading if len(chunks) == 1 else f"{current_heading} (part {idx + 1})"
            content_str = f"## {hp}\n\n{chunk}"
            slices.append({
                "slice_id": sid,
                "kind": "section",
                "title": slice_title,
                "heading_path": hp,
                "tokens": estimate_tokens(content_str),
                "rows": None,
                "search_text": f"{hp} {chunk}",
                "content": content_str,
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
                md_table, row_count, flat = table_to_content(child, warnings)
                if row_count > 0 or md_table:
                    tbl_i += 1
                    hp = current_path()
                    caption_tag = child.find("caption")
                    tbl_title = clean_text(caption_tag.get_text(" ", strip=True)) if caption_tag else f"Table: {current_heading}"
                    slices.append({
                        "slice_id": f"t{tbl_i}",
                        "kind": "table",
                        "title": tbl_title,
                        "heading_path": hp,
                        "tokens": estimate_tokens(md_table),
                        "rows": row_count,
                        "search_text": f"{hp} {tbl_title} {flat}",
                        "content": md_table,
                    })

            elif name == "figure" and child.find("table"):
                walk(child)

            elif name in ("figure", "svg", "canvas"):
                chart = chart_to_content(child, warnings)
                if chart:
                    flush_section()
                    chart_title, content_str, flat = chart
                    cht_i += 1
                    hp = current_path()
                    slices.append({
                        "slice_id": f"c{cht_i}",
                        "kind": "chart",
                        "title": chart_title,
                        "heading_path": hp,
                        "tokens": estimate_tokens(content_str),
                        "rows": None,
                        "search_text": f"{hp} {flat}",
                        "content": content_str,
                    })

            elif name in ("p", "pre", "blockquote"):
                txt = (
                    child.get_text("\n", strip=True)
                    if name == "pre"
                    else clean_text(child.get_text(" ", strip=True))
                )
                if txt:
                    current_blocks.append(f"```\n{txt}\n```" if name == "pre" else txt)

            elif name in ("ul", "ol"):
                items = [
                    f"- {clean_text(li.get_text(' ', strip=True))}"
                    for li in child.find_all("li", recursive=False)
                ]
                items = [it for it in items if len(it) > 2]
                if items:
                    current_blocks.append("\n".join(items))

            else:
                walk(child)

    walk(root)
    flush_section()

    # Fallback: if a page had visible text without structured tags, expose it as s1
    if not slices and raw_visible:
        content_str = f"## {title}\n\n{raw_visible[:20000]}"
        slices.append({
            "slice_id": "s1",
            "kind": "section",
            "title": title,
            "heading_path": title,
            "tokens": estimate_tokens(content_str),
            "rows": None,
            "search_text": f"{title} {raw_visible[:20000]}",
            "content": content_str,
        })

    warnings = dedupe_warnings(warnings)
    return title, page_date, warnings, total_tokens, slices
