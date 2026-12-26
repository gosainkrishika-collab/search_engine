from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import httpx

DEFAULT_QUERIES_PATH = Path(__file__).with_name("queries.json")
DEFAULT_BASE_URL = "http://127.0.0.1:8000"


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def extract_slice_text(content: dict[str, Any]) -> str:
    """Flatten section, table, or chart content into searchable text for eval checks."""
    parts: list[str] = []
    for key in ("markdown", "caption"):
        val = content.get(key)
        if isinstance(val, str):
            parts.append(val)
    for key in ("alt_texts", "labels"):
        val = content.get(key)
        if isinstance(val, list):
            parts.extend(str(item) for item in val)
    return "\n".join(parts)


def make_client(base_url: str, in_process: bool):
    if in_process:
        root = Path(__file__).resolve().parent.parent
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from fastapi.testclient import TestClient
        from app.main import app

        return TestClient(app)
    return httpx.Client(base_url=base_url.rstrip("/"), timeout=30.0)


def post_json(client: Any, path: str, payload: dict[str, Any]) -> tuple[dict[str, Any], float]:
    start = time.perf_counter()
    resp = client.post(path, json=payload)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    resp.raise_for_status()
    return resp.json(), elapsed_ms


def run_eval(queries_path: Path, base_url: str, in_process: bool, force_refresh: bool) -> int:
    queries: list[dict[str, Any]] = json.loads(queries_path.read_text(encoding="utf-8"))
    if not queries:
        print(f"No queries found in {queries_path}")
        return 1

    find_hits = 0
    slice_hits = 0
    warning_hits = 0
    no_leak_hits = 0
    savings_list: list[float] = []

    find_times: list[float] = []
    inspect_times: list[float] = []
    inspect_cached_times: list[float] = []
    open_times: list[float] = []

    passed_all = 0
    mode = "in-process TestClient" if in_process else base_url
    print(f"\nRunning {len(queries)} eval queries against {mode}\n" + "-" * 72)

    with make_client(base_url, in_process) as client:
        for case in queries:
            cid = case["id"]
            query = case["query"]
            role = case.get("role", "any")
            freshness = case.get("freshness", "any")
            expect_url = case.get("expect_url_contains", "").lower()
            slice_query = case.get("expect_slice_query") or query
            expect_terms = [t.lower() for t in case.get("expect_slice_contains", [])]
            expect_warnings = set(case.get("expect_warnings_include", []))
            min_savings = float(case.get("min_token_savings_pct", 0.0))

            try:
                # 1. /find
                find_data, t_find = post_json(
                    client,
                    "/find",
                    {"query": query, "role": role, "freshness": freshness, "limit": 5},
                )
                find_times.append(t_find)
                results = find_data.get("results", [])
                top3_urls = [r["url"] for r in results[:3]]
                find_ok = any(expect_url in u.lower() for u in top3_urls) if expect_url else bool(results)
                if find_ok:
                    find_hits += 1

                # Pick the expected URL if present, otherwise top result
                target_url = next(
                    (r["url"] for r in results if expect_url and expect_url in r["url"].lower()),
                    results[0]["url"] if results else "",
                )
                if not target_url:
                    print(f"[FAIL] {cid}: /find returned no results")
                    continue

                # 2. /inspect (first call)
                inspect_data, t_insp = post_json(
                    client,
                    "/inspect",
                    {
                        "url": target_url,
                        "query": slice_query,
                        "freshness": freshness,
                        "force_refresh": force_refresh,
                    },
                )
                inspect_times.append(t_insp)

                # Second /inspect call to measure warm cache latency
                _, t_insp_cached = post_json(
                    client,
                    "/inspect",
                    {
                        "url": target_url,
                        "query": slice_query,
                        "freshness": freshness,
                        "force_refresh": False,
                    },
                )
                inspect_cached_times.append(t_insp_cached)

                outline = inspect_data.get("outline", [])
                warnings = set(inspect_data.get("warnings", []))
                total_page_tokens = int(inspect_data.get("total_page_tokens", 0))

                # Ensure /inspect never leaks full page content fields
                no_leak_ok = "content" not in inspect_data and all(
                    "content" not in item and "markdown" not in item for item in outline
                )
                if no_leak_ok:
                    no_leak_hits += 1

                warn_ok = expect_warnings.issubset(warnings)
                if warn_ok:
                    warning_hits += 1

                # 3. /open top 2 slices
                top_slices = outline[:2]
                opened_texts: list[str] = []
                returned_tokens = 0
                for item in top_slices:
                    open_data, t_open = post_json(
                        client,
                        "/open",
                        {"url": target_url, "slice_id": item["slice_id"]},
                    )
                    open_times.append(t_open)
                    opened_texts.append(extract_slice_text(open_data.get("content", {})))
                    returned_tokens += int(open_data.get("est_tokens", 0))

                combined = "\n".join(opened_texts).lower()
                slice_ok = all(term in combined for term in expect_terms) if expect_terms else bool(top_slices)
                if slice_ok:
                    slice_hits += 1

                # Token savings of opening top-1 slice vs. entire cleaned page
                top1_tokens = int(top_slices[0]["est_tokens"]) if top_slices else returned_tokens
                savings_pct = (
                    max(0.0, (1.0 - (top1_tokens / total_page_tokens)) * 100.0)
                    if total_page_tokens > 0
                    else 0.0
                )
                savings_list.append(savings_pct)
                savings_ok = savings_pct >= min_savings

                case_ok = find_ok and slice_ok and warn_ok and no_leak_ok and savings_ok
                if case_ok:
                    passed_all += 1

                status = "PASS" if case_ok else "WARN"
                top_ids = ", ".join(item["slice_id"] for item in top_slices) or "none"
                print(
                    f"[{status}] {cid:<28} "
                    f"find={'OK' if find_ok else 'MISS'} "
                    f"slice={'OK' if slice_ok else 'MISS'}({top_ids}) "
                    f"warn={'OK' if warn_ok else 'MISS'} "
                    f"saved={savings_pct:5.1f}% (target {min_savings:.0f}%) "
                    f"tokens={top1_tokens}/{total_page_tokens}"
                )
                if not warn_ok:
                    missing = sorted(expect_warnings - warnings)
                    print(f"       missing warnings: {missing} (got {sorted(warnings)})")
                if not slice_ok:
                    missing_t = [t for t in expect_terms if t not in combined]
                    print(f"       missing slice terms: {missing_t}")

            except Exception as exc:
                print(f"[FAIL] {cid:<28} error: {exc}")

    n = len(queries)
    avg_savings = (sum(savings_list) / len(savings_list)) if savings_list else 0.0

    print("-" * 72)
    print("BENCHMARK SCORECARD")
    print(f"  Overall pass:            {passed_all}/{n}")
    print(f"  /find hit rate (top 3):  {find_hits}/{n} ({find_hits / n * 100:.0f}%)")
    print(f"  /inspect no-leak check:  {no_leak_hits}/{n} ({no_leak_hits / n * 100:.0f}%)")
    print(f"  /inspect warning check:  {warning_hits}/{n} ({warning_hits / n * 100:.0f}%)")
    print(f"  /open hit rate (top 2):  {slice_hits}/{n} ({slice_hits / n * 100:.0f}%)")
    print(f"  Avg top-1 token savings: {avg_savings:.1f}%")
    print(
        f"  Latency p50 / p95 (ms):"
        f"  find={percentile(find_times, 50):.1f}/{percentile(find_times, 95):.1f}"
        f" | inspect={percentile(inspect_times, 50):.1f}/{percentile(inspect_times, 95):.1f}"
        f" | inspect(cached)={percentile(inspect_cached_times, 50):.1f}/{percentile(inspect_cached_times, 95):.1f}"
        f" | open={percentile(open_times, 50):.1f}/{percentile(open_times, 95):.1f}"
    )
    print("-" * 72)
    return 0 if passed_all == n else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the Agent Search Engine (/find, /inspect, /open).")
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES_PATH, help="Path to queries JSON file")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Running FastAPI base URL")
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Run directly against app.main:app via TestClient (no separate server needed)",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Bypass SQLite cache on the first /inspect call to measure cold fetch latency",
    )
    args = parser.parse_args()
    raise SystemExit(run_eval(args.queries, args.base_url, args.in_process, args.force_refresh))


if __name__ == "__main__":
    main()
