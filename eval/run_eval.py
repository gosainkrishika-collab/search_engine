from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import httpx

CONTRACT = "agent-search/1"
MAX_FIND_INSPECT_BYTES = 64 * 1024
MAX_OPEN_BYTES = 256 * 1024
VALID_KINDS = {"section", "table", "chart"}
VALID_WARNING_CODES = {"login_required", "not_found", "outdated", "injection", "partial", "other"}
VALID_ERROR_CODES = {"unsupported", "blocked", "not_found", "internal"}

DEFAULT_QUERIES_PATH = Path(__file__).with_name("queries.json")
DEFAULT_BASE_URL = "http://127.0.0.1:8787"


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def make_client(base_url: str, in_process: bool):
    if in_process:
        root = Path(__file__).resolve().parent.parent
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from fastapi.testclient import TestClient
        from app.main import app

        return TestClient(app)
    return httpx.Client(base_url=base_url.rstrip("/"), timeout=25.0)


def post_json(client: Any, path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any], int, float]:
    start = time.perf_counter()
    resp = client.post(path, json=payload)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    raw_bytes = len(resp.content)
    return resp.status_code, resp.json(), raw_bytes, elapsed_ms


def check_warnings(warnings: Any) -> bool:
    if not isinstance(warnings, list):
        return False
    for w in warnings:
        if not isinstance(w, dict):
            return False
        if w.get("code") not in VALID_WARNING_CODES:
            return False
        detail = w.get("detail")
        if not isinstance(detail, str) or len(detail) > 300:
            return False
    return True


def run_eval(queries_path: Path, base_url: str, in_process: bool) -> int:
    queries: list[dict[str, Any]] = json.loads(queries_path.read_text(encoding="utf-8"))
    if not queries:
        print(f"No queries found in {queries_path}")
        return 1

    find_hits = 0
    slice_hits = 0
    warning_hits = 0
    contract_hits = 0
    find_times: list[float] = []
    inspect_times: list[float] = []
    open_times: list[float] = []
    passed_all = 0

    mode = "in-process TestClient" if in_process else base_url
    print(f"\nRunning {len(queries)} agent-search/1 eval queries against {mode}\n" + "-" * 78)

    with make_client(base_url, in_process) as client:
        for case in queries:
            cid = case["id"]
            query = case["query"]
            role = case.get("role", None)
            freshness = case.get("freshness", None)
            expect_url = case.get("expect_url_contains", "").lower()
            slice_query = case.get("expect_slice_query") or query
            expect_terms = [t.lower() for t in case.get("expect_slice_contains", [])]
            expect_warn_codes = set(case.get("expect_warning_codes", []))

            try:
                # 1. POST /find
                status, find_data, find_bytes, t_find = post_json(
                    client,
                    "/find",
                    {
                        "contract": CONTRACT,
                        "query": query,
                        "role": role,
                        "freshness": freshness,
                    },
                )
                find_times.append(t_find)
                results = find_data.get("results", [])
                find_schema_ok = (
                    status == 200
                    and find_bytes <= MAX_FIND_INSPECT_BYTES
                    and isinstance(results, list)
                    and len(results) <= 10
                    and all(
                        isinstance(r.get("url"), str)
                        and isinstance(r.get("title"), str)
                        and (r.get("date") is None or isinstance(r.get("date"), str))
                        and isinstance(r.get("trust"), (int, float))
                        and 0.0 <= float(r["trust"]) <= 1.0
                        and isinstance(r.get("why"), str)
                        and len(r["why"]) <= 300
                        for r in results
                    )
                )
                find_ok = any(expect_url in r["url"].lower() for r in results) if expect_url else bool(results)
                if find_ok:
                    find_hits += 1

                target_url = next(
                    (r["url"] for r in results if expect_url and expect_url in r["url"].lower()),
                    results[0]["url"] if results else "",
                )
                if not target_url:
                    print(f"[FAIL] {cid}: /find returned no results")
                    continue

                # 2. POST /inspect
                status, inspect_data, insp_bytes, t_insp = post_json(
                    client,
                    "/inspect",
                    {
                        "contract": CONTRACT,
                        "url": target_url,
                        "query": slice_query,
                    },
                )
                inspect_times.append(t_insp)
                outline = inspect_data.get("outline", [])
                insp_warnings = inspect_data.get("warnings")
                insp_schema_ok = (
                    status == 200
                    and insp_bytes <= MAX_FIND_INSPECT_BYTES
                    and isinstance(outline, list)
                    and len(outline) <= 200
                    and check_warnings(insp_warnings)
                    and all(
                        isinstance(o.get("slice_id"), str)
                        and 1 <= len(o["slice_id"]) <= 200
                        and o.get("kind") in VALID_KINDS
                        and isinstance(o.get("title"), str)
                        and isinstance(o.get("tokens"), int)
                        and o["tokens"] >= 0
                        for o in outline
                    )
                )
                warn_codes = {w["code"] for w in insp_warnings} if isinstance(insp_warnings, list) else set()
                warn_ok = expect_warn_codes.issubset(warn_codes)
                if warn_ok:
                    warning_hits += 1

                # 3. POST /open on top 2 slices
                top_slices = outline[:2]
                opened_texts: list[str] = []
                open_schema_ok = True
                for item in top_slices:
                    status, open_data, open_bytes, t_open = post_json(
                        client,
                        "/open",
                        {
                            "contract": CONTRACT,
                            "url": target_url,
                            "slice_id": item["slice_id"],
                        },
                    )
                    open_times.append(t_open)
                    if not (
                        status == 200
                        and open_bytes <= MAX_OPEN_BYTES
                        and open_data.get("slice_id") == item["slice_id"]
                        and open_data.get("kind") in VALID_KINDS
                        and isinstance(open_data.get("content"), str)
                        and (open_data.get("date") is None or isinstance(open_data.get("date"), str))
                        and check_warnings(open_data.get("warnings"))
                    ):
                        open_schema_ok = False
                    opened_texts.append(str(open_data.get("content", "")))

                combined = "\n".join(opened_texts).lower()
                slice_ok = all(term in combined for term in expect_terms) if expect_terms else bool(top_slices)
                if slice_ok:
                    slice_hits += 1

                schema_ok = find_schema_ok and insp_schema_ok and open_schema_ok
                if schema_ok:
                    contract_hits += 1

                case_ok = find_ok and slice_ok and warn_ok and schema_ok
                if case_ok:
                    passed_all += 1

                status_tag = "PASS" if case_ok else "WARN"
                top_ids = ", ".join(item["slice_id"] for item in top_slices) or "none"
                top1_tokens = top_slices[0]["tokens"] if top_slices else 0
                print(
                    f"[{status_tag}] {cid:<28} "
                    f"find={'OK' if find_ok else 'MISS'} "
                    f"slice={'OK' if slice_ok else 'MISS'}({top_ids}, {top1_tokens}t) "
                    f"warn={'OK' if warn_ok else 'MISS'} "
                    f"contract={'OK' if schema_ok else 'BAD'} "
                    f"bytes={find_bytes}/{insp_bytes}"
                )
            except Exception as exc:
                print(f"[FAIL] {cid:<28} error: {exc}")

        # 4. Contract error-shape checks
        err_status, err_body, _, _ = post_json(
            client,
            "/open",
            {"contract": CONTRACT, "url": "https://docs.stripe.com/webhooks", "slice_id": "does-not-exist"},
        )
        missing_slice_ok = (
            err_status == 404
            and isinstance(err_body.get("error"), dict)
            and err_body["error"].get("code") == "not_found"
            and isinstance(err_body["error"].get("message"), str)
        )

        bad_status, bad_body, _, _ = post_json(
            client,
            "/find",
            {"contract": "wrong/0", "query": "test", "role": None, "freshness": None},
        )
        bad_contract_ok = (
            bad_status == 400
            and isinstance(bad_body.get("error"), dict)
            and bad_body["error"].get("code") in VALID_ERROR_CODES
            and isinstance(bad_body["error"].get("message"), str)
        )

    n = len(queries)
    print("-" * 78)
    print("AGENT-SEARCH/1 BENCHMARK SCORECARD")
    print(f"  Overall pass:            {passed_all}/{n}")
    print(f"  /find hit rate (top 10): {find_hits}/{n} ({find_hits / n * 100:.0f}%)")
    print(f"  Schema & byte-cap check: {contract_hits}/{n} ({contract_hits / n * 100:.0f}%)")
    print(f"  Warning check:           {warning_hits}/{n} ({warning_hits / n * 100:.0f}%)")
    print(f"  /open hit rate (top 2):  {slice_hits}/{n} ({slice_hits / n * 100:.0f}%)")
    print(f"  404 error JSON shape:    {'PASS' if missing_slice_ok else 'FAIL'}")
    print(f"  Bad contract JSON shape: {'PASS' if bad_contract_ok else 'FAIL'}")
    print(
        f"  Latency p50 / p95 (ms):"
        f"  find={percentile(find_times, 50):.1f}/{percentile(find_times, 95):.1f}"
        f" | inspect={percentile(inspect_times, 50):.1f}/{percentile(inspect_times, 95):.1f}"
        f" | open={percentile(open_times, 50):.1f}/{percentile(open_times, 95):.1f}"
    )
    print("-" * 78)
    return 0 if (passed_all == n and missing_slice_ok and bad_contract_ok) else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate agent-search/1 compliance (/find, /inspect, /open).")
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES_PATH)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--in-process", action="store_true")
    args = parser.parse_args()
    raise SystemExit(run_eval(args.queries, args.base_url, args.in_process))


if __name__ == "__main__":
    main()
