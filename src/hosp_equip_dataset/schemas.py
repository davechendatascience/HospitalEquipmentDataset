from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, HttpUrl, Field


class CandidateImage(BaseModel):
    """A single candidate result returned from Google Custom Search."""

    class_id: str
    query: str
    rank: int = Field(ge=1)
    page_start: int = Field(ge=1, default=1)

    image_url: HttpUrl
    source_page_url: HttpUrl

    retrieved_at: str  # ISO-8601 string to keep things simple in early versions


class LicenseDecision(BaseModel):
    status: Literal["allow", "reject"]
    license_id: str  # e.g., CC-BY-4.0, CC0-1.0, PUBLIC_DOMAIN, UNKNOWN
    reason: str

    attribution_text: str | None = None
    author: str | None = None
    license_url: HttpUrl | None = None


class DownloadRecord(BaseModel):
    image_id: str
    candidate: CandidateImage

    final_image_url: HttpUrl
    sha256: str
    content_type: str | None = None
    bytes: int = Field(ge=0)

    license: LicenseDecision


