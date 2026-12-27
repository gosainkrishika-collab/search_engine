# Hack the Flame 2.0 benchmark guide

This project exposes the `agent-search/1` contract through three JSON `POST` endpoints. Run the server locally on `127.0.0.1:8787`; the benchmark script starts it with the command configured in `ENGINE_CMD`.

## Endpoints

| Endpoint | Request fields | Successful response |
| --- | --- | --- |
| `/find` | `contract`, `query`; optional `role`, `freshness`, `source`, `account` | `results` containing `url`, `title`, `date`, `trust`, and `why` |
| `/inspect` | `contract`, `url`, `query`; optional `account` | `outline` (up to 200 slices) and `warnings` |
| `/open` | `contract`, `url`, `slice_id`; optional `account` | `slice_id`, `kind`, `content`, `date`, and `warnings` |

Every request should use `"contract": "agent-search/1"`. A slice kind must be `section`, `table`, or `chart`. Warning objects use a code from `login_required`, `not_found`, `outdated`, `injection`, `partial`, or `other`, plus a detail string of at most 300 characters. Include `warnings`, even when it is empty.

## Errors

Error replies use this shape:

```json
{
  "error": {
    "code": "not_found",
    "message": "No such slice."
  }
}
```

Allowed error codes are `unsupported`, `blocked`, `not_found`, and `internal`.

## Run locally

Set the server command and port, then run the benchmark script in check mode:

```bash
export ENGINE_CMD="python3 server.py --port 8787" PORT=8787
QUERY="A query that returns at least one result and one slice" bash run-benchmark.sh
```

`MODE=check` is local by default. Practice and final runs submit to the Flame event. Follow the script's reported wait time if a new submission is rate limited. Use the exact benchmark URLs provided in each request.

## Contract review of this repository

The route paths, required response fields, slice kinds, warning shape, error shape, and 200-slice limit are implemented in `app/main.py` and `app/models.py`.

The `account` object accepts `username`, `password`, `login_url`, and `cookie`. The fetchers forward a supplied cookie only to the same origin as the requested benchmark page or search URL, and do not log account values. The instructions provided here do not define a login request using the username, password, or login URL, so the app does not invent one. If a benchmark request supplies a usable cookie, the current code can use it; if access requires a login flow without a cookie, the provided contract does not specify how to perform that flow.

Other responses are mapped to contract errors: invalid request or contract data becomes `unsupported`; upstream authorization failures become a `login_required` warning; missing pages/slices become a `not_found` warning or error; and upstream failures become `blocked` or `internal` errors.
