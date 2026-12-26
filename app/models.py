from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Shared Types
# ---------------------------------------------------------------------------

SliceType = Literal["section", "table", "chart"]

PageRole = Literal[
    "any",
    "docs",
    "api_reference",
    "changelog",
    "spec",
    "tutorial",
    "blog",
    "pricing",
    "marketing",
    "forum",
    "general",
]


# ---------------------------------------------------------------------------
# /find Schemas
# ---------------------------------------------------------------------------

class FindRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Search query from the agent")
    role: str = Field(
        default="any",
        description="e.g. any, docs, api_reference, changelog, blog, pricing",
    )
    freshness: str = Field(
        default="any",
        description="e.g. any, 7d, 30d, 90d, 1y",
    )
    limit: int = Field(default=5, ge=1, le=20)


class FindResult(BaseModel):
    url: str
    title: str
    date: str | None = None
    role: str
    trust_score: float = Field(..., ge=0.0, le=1.0)
    why_it_fits: str


class FindResponse(BaseModel):
    query: str
    source: str
    results: list[FindResult]


# ---------------------------------------------------------------------------
# /inspect Schemas
# ---------------------------------------------------------------------------

class InspectRequest(BaseModel):
    url: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)
    freshness: str = Field(default="any")
    force_refresh: bool = False


class OutlineItem(BaseModel):
    slice_id: str
    type: SliceType
    heading: str
    heading_path: str
    est_tokens: int = Field(..., ge=0)
    score: float = Field(..., ge=0.0, le=1.0)
    rows: int | None = None


class InspectResponse(BaseModel):
    url: str
    final_url: str
    title: str
    date: str | None = None
    cached: bool
    warnings: list[str]
    total_page_tokens: int = Field(..., ge=0)
    outline: list[OutlineItem]


# ---------------------------------------------------------------------------
# /open Schemas
# ---------------------------------------------------------------------------

class OpenRequest(BaseModel):
    url: str = Field(..., min_length=1)
    slice_id: str = Field(..., min_length=1)


class OpenResponse(BaseModel):
    url: str
    final_url: str
    slice_id: str
    type: SliceType
    heading_path: str
    date: str | None = None
    est_tokens: int = Field(..., ge=0)
    warnings: list[str]
    content: dict[str, Any]


# ---------------------------------------------------------------------------
# Optional Internal Models (for store.py, slicer.py, providers/)
# ---------------------------------------------------------------------------

class SearchCandidate(BaseModel):
    url: str
    title: str
    snippet: str = ""
    date: str | None = None
    role: str = "general"


class SectionContent(BaseModel):
    markdown: str


class TableContent(BaseModel):
    headers: list[str]
    rows: list[list[str]]
    markdown: str


class ChartContent(BaseModel):
    caption: str
    alt_texts: list[str] = Field(default_factory=list)
    labels: list[str] = Field(default_factory=list)
    has_canvas: bool = False


class SliceRecord(BaseModel):
    slice_id: str
    type: SliceType
    heading: str
    heading_path: str
    est_tokens: int = Field(..., ge=0)
    rows: int | None = None
    search_text: str
    content: dict[str, Any]


class PageRecord(BaseModel):
    url: str
    final_url: str
    title: str
    page_date: str | None = None
    warnings: list[str] = Field(default_factory=list)
    total_tokens: int = Field(default=0, ge=0)
