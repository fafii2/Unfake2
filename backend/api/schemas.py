"""
Pydantic schemas for the UnFake API contract.

These models define the exact shape of requests and responses
exchanged between the browser extension and the backend.
"""

from __future__ import annotations

from datetime import date as dt_date
from enum import Enum
import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, HttpUrl


# ---------- Enums ----------

class InputType(str, Enum):
    """How the claim was captured by the extension."""
    TEXT = "text"
    IMAGE_OCR = "image_ocr"


class VerifyStatus(str, Enum):
    """Overall status of the verification request."""
    COMPLETED = "completed"
    TRIAGE_REJECTED = "triage_rejected"
    ERROR = "error"


class Verdict(str, Enum):
    """Verdict based on the available evidence."""
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    MIXED = "mixed"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    UNAVAILABLE = "unavailable"
    # The text matches a report published by a trusted outlet. Set only by the headline matcher in code,
    # never by a model; it shows the statement was published, not that every detail is true.
    REPORTED = "reported"


class EvidenceRelevance(str, Enum):
    """How a piece of evidence relates to the claim."""
    SUPPORTING = "supporting"
    CONTRADICTING = "contradicting"
    CONTEXTUAL = "contextual"


class EvidenceSourceType(str, Enum):
    """Where the evidence was retrieved from."""
    LOCAL_ARCHIVE = "local_archive"
    WEB_SEARCH = "web_search"


# ---------- Request ----------

def _clean_override_text(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", str(value))
    cleaned = " ".join(cleaned.split()).strip()
    return cleaned or None


class PageContext(BaseModel):
    """What the extension read from a trusted news page (never sent for other sites)."""
    url: str = Field(max_length=2048)
    title: str = Field(default="", max_length=500)
    site_name: str = Field(default="", max_length=120)
    published_time: str = Field(default="", max_length=40)
    selection_in_article: bool = False

    @field_validator("title", "site_name", "published_time", mode="before")
    @classmethod
    def clean_text(cls, v):
        return _clean_override_text(v) or ""


class VerifyRequest(BaseModel):
    """Request body for POST /api/v1/verify."""
    claim: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="The factual statement to verify.",
    )
    input_type: InputType = Field(
        ...,
        description="How the claim was captured (text selection or OCR).",
    )
    subject_override: Optional[str] = Field(
        default=None,
        max_length=200,
        description="Optional user-specified subject override.",
    )
    place_override: Optional[str] = Field(
        default=None,
        max_length=200,
        description="Optional user-specified place override.",
    )
    date_override: Optional[str] = Field(
        default=None,
        max_length=32,
        description="Optional user-specified ISO date override (YYYY-MM-DD).",
    )
    claim_interpretation_override: Optional[str] = Field(
        default=None,
        max_length=300,
        description="Optional user-corrected clear restatement of the claim (\"Checked as ...\").",
    )
    page_context: Optional["PageContext"] = Field(
        default=None,
        description="Page the text was selected on; only honored for trusted news sites.",
    )

    @field_validator("page_context", mode="before")
    @classmethod
    def keep_trusted_page_context(cls, value):
        """Drop (not reject) page context whose address is not a trusted news source."""
        if not value:
            return None
        from services.retrieval import allowed_source

        url = value.get("url") if isinstance(value, dict) else getattr(value, "url", "")
        return value if isinstance(url, str) and allowed_source(url) else None

    @field_validator("claim")
    @classmethod
    def claim_must_not_be_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Claim must not be empty or whitespace-only.")
        return stripped

    @field_validator("subject_override", "place_override", "claim_interpretation_override", mode="before")
    @classmethod
    def sanitize_text_override(cls, v: Optional[str]) -> Optional[str]:
        return _clean_override_text(v)

    @field_validator("date_override", mode="before")
    @classmethod
    def validate_iso_date_override(cls, v: Optional[str]) -> Optional[str]:
        cleaned = _clean_override_text(v)
        if cleaned is None:
            return None
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", cleaned):
            raise ValueError("date_override must be in YYYY-MM-DD ISO format.")
        parsed = dt_date.fromisoformat(cleaned)
        if parsed.year < 1900 or parsed.year > 2099:
            raise ValueError("date_override year must be between 1900 and 2099.")
        return parsed.isoformat()


# ---------- Response ----------

class EvidenceItem(BaseModel):
    """A single piece of retrieved evidence."""
    title: str
    source_url: str
    id: str = ""
    publisher: str
    published_date: Optional[str] = None
    pub_date_source: Optional[Literal["tavily", "url_pattern", "text"]] = None
    source_tier: Optional[str] = None
    snippet: str
    relevance: EvidenceRelevance
    source_type: EvidenceSourceType

    @field_validator("source_url")
    @classmethod
    def safe_source_url(cls, value: str) -> str:
        return str(HttpUrl(value))


class TriageResult(BaseModel):
    """Triage engine classification result."""
    is_verifiable: bool
    category: Optional[str] = None
    reason: str


class SlotOutcomeItem(BaseModel):
    """Per-slot comparison status for what/where/when/subject."""
    slot: Literal["what", "where", "when", "subject"]
    claim_value: str = ""
    status: Literal["match", "mismatch", "contained", "unknown", "partial"] = "unknown"
    user_specified: bool = False
    note: str = ""


class AssumptionItem(BaseModel):
    """Assumption made during claim understanding or user override."""
    field: str
    raw: str = ""
    resolved: str = ""
    ambiguous: bool = False
    candidates: list[str] = Field(default_factory=list)
    note: str = ""
    user_specified: bool = False


class DiscardedSummary(BaseModel):
    """Count and non-textual reasons for pre-filtered articles."""
    count: int = Field(default=0, ge=0)
    reasons: list[str] = Field(default_factory=list)


class EvidenceSpanSummary(BaseModel):
    """Extracted slot spans per kept evidence item for expandable UI details."""
    evidence_id: str
    place: str = "unknown"
    place_span: str = ""
    event_date: str = "unknown"
    event_date_span: str = ""
    event_type: str = "unknown"
    subject: str = "unknown"


class ClosestMatchItem(BaseModel):
    """Top matching/near-matching retrieved source surfaced for transparency."""
    publisher: str
    published_date: Optional[str] = None
    pub_date_source: Optional[Literal["tavily", "url_pattern", "text"]] = None
    source_tier: Optional[str] = None
    source_url: str
    title: str
    matched_anchors: list[str] = Field(default_factory=list)
    why_not_qualifying: list[str] = Field(default_factory=list)


class HeadlineDifference(BaseModel):
    """One detail where the text differs from the published headline."""
    field: Literal["number", "person", "outcome", "negation", "date", "place", "wording"]
    claim_value: str = ""
    published_value: str = ""


class HeadlineMatch(BaseModel):
    """The published report a headline match is based on."""
    kind: Literal["exact", "near", "paraphrase", "altered", "fact_check", "old"]
    matched_title: str
    matched_url: str
    publisher: str
    published_date: Optional[str] = None
    source_tier: str = "other"
    similarity: float = Field(default=0.0, ge=0.0, le=1.0)
    differences: list[HeadlineDifference] = Field(default_factory=list)
    also_reported_by: list[str] = Field(default_factory=list)
    via: Literal["page", "index", "search"] = "index"

    @field_validator("matched_url")
    @classmethod
    def safe_matched_url(cls, value: str) -> str:
        return str(HttpUrl(value))


class VerifyResponse(BaseModel):
    """Successful response from POST /api/v1/verify."""
    status: VerifyStatus
    verdict: Optional[Verdict] = None
    explanation: str
    confidence: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Empirically calibrated verdict reliability; null until a matching calibration artifact is configured.",
    )
    triage: Optional[TriageResult] = None
    evidence: list[EvidenceItem] = Field(default_factory=list)
    original_claim: str
    input_type: Optional[InputType] = None
    processing_time_ms: int = Field(ge=0)
    warnings: list[str] = Field(default_factory=list)
    timings: dict[str, float] = Field(default_factory=dict)
    evaluation_method: str = "none"
    confidence_kind: str = "unavailable"
    slot_outcomes: Optional[dict[str, SlotOutcomeItem]] = None
    assumptions: list[AssumptionItem] = Field(default_factory=list)
    searched_queries: list[str] = Field(default_factory=list)
    missing_slots: list[str] = Field(default_factory=list)
    discarded_summary: Optional[DiscardedSummary] = None
    evidence_spans: list[EvidenceSpanSummary] = Field(default_factory=list)
    closest_matches: list[ClosestMatchItem] = Field(default_factory=list)
    headline_match: Optional[HeadlineMatch] = None
    interpreted_claim: str = ""
    claim_kind: str = ""
    interpretation_source: str = ""


class ErrorResponse(BaseModel):
    """Error response body."""
    status: str = "error"
    error_code: str
    message: str
