from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Shared agent-search/1 Types
# ---------------------------------------------------------------------------

CONTRACT_VERSION = "agent-search/1"

SliceKind = Literal["section", "table", "chart"]

WarningCode = Literal[
    "login_required",
    "not_found",
    "outdated",
    "injection",
    "partial",
    "other",
]

ErrorCode = Literal[
    "unsupported",
    "blocked",
    "not_found",
    "internal",
]

PageRole = Literal[
    "docs",
    "api_reference",
    "changelog",
    "spec",
    "tutorial",
    "blog",
    "pricing",
    "finance",
    "security",
    "legal",
    "general",
]


# ---------------------------------------------------------------------------
# Common Request / Warning / Error Models
# ---------------------------------------------------------------------------

class AccountCredentials(BaseModel):
    """Optional benchmark test-site auth. Never log or persist raw values."""
    username: str = ""
    password: str = ""
    login_url: str = ""
    cookie: str = ""


class FreshnessFilter(BaseModel):
    max_age_days: int = Field(..., gt=0)


class SearchSource(BaseModel):
    search_url: str = Field(..., min_length=1)


class WarningItem(BaseModel):
    code: WarningCode
    detail: str = Field(..., max_length=300)


class ErrorDetail(BaseModel):
    code: ErrorCode
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail


# ---------------------------------------------------------------------------
# POST /find Schemas
# ---------------------------------------------------------------------------

class FindRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    contract: str = Field(default=CONTRACT_VERSION)
    query: str = Field(..., min_length=1, description="Search query from the agent")
    role: str | None = Field(default=None, description="Optional target role or null")
    freshness: FreshnessFilter | None = Field(
        default=None,
        description="Optional { max_age_days: positive integer } or null",
    )
    source: SearchSource | None = Field(
        default=None,
        description="Optional { search_url } for benchmark test-site search",
    )
    account: AccountCredentials | None = None


class FindResult(BaseModel):
    url: str
    title: str
    date: str | None = None
    trust: float = Field(..., ge=0.0, le=1.0)
    why: str = Field(..., max_length=300)


class FindResponse(BaseModel):
    results: list[FindResult]


# ---------------------------------------------------------------------------
# POST /inspect Schemas
# ---------------------------------------------------------------------------

class InspectRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    contract: str = Field(default=CONTRACT_VERSION)
    url: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)
    account: AccountCredentials | None = None


class OutlineItem(BaseModel):
    slice_id: str = Field(..., min_length=1, max_length=200)
    kind: SliceKind
    title: str
    tokens: int = Field(..., ge=0)


class InspectResponse(BaseModel):
    outline: list[OutlineItem]
    warnings: list[WarningItem]


# ---------------------------------------------------------------------------
# POST /open Schemas
# ---------------------------------------------------------------------------

class OpenRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    contract: str = Field(default=CONTRACT_VERSION)
    url: str = Field(..., min_length=1)
    slice_id: str = Field(..., min_length=1)
    account: AccountCredentials | None = None


class OpenResponse(BaseModel):
    slice_id: str
    kind: SliceKind
    content: str
    date: str | None = None
    warnings: list[WarningItem]


# ---------------------------------------------------------------------------
# Internal Models (for store.py, slicer.py, providers/)
# ---------------------------------------------------------------------------

class SearchCandidate(BaseModel):
    url: str
    title: str
    snippet: str = ""
    date: str | None = None
    role: str = "general"


class SliceRecord(BaseModel):
    slice_id: str
    kind: SliceKind
    title: str
    heading_path: str
    tokens: int = Field(..., ge=0)
    rows: int | None = None
    search_text: str
    content: str


class PageRecord(BaseModel):
    url: str
    final_url: str
    title: str
    page_date: str | None = None
    warnings: list[dict[str, Any]] = Field(default_factory=list)
    total_tokens: int = Field(default=0, ge=0)
