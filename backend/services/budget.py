"""Per-request provider call budget tracking and shared validation/disagreement counters."""
import threading

_COUNTER_STAGES = (
    "schema_parse",
    "unique_evidence_id",
    "verbatim_quote",
    "verdict_stance_matrix",
    "bracket_audit",
    "anti_url",
    "model_rule_disagreement",
    "present_tense_disagreement",
    "off_taxonomy_event_type",
    "high_stakes_polarity_downgrade",
    "would_support_if_single_source",
    "claim_type_override",
    "canonical_claim_ungrounded",
    "claim_match_ungrounded",
    "high_stakes_disagreement",
)
_COUNTER_LOCK = threading.Lock()
_VALIDATION_REJECTION_COUNTS: dict[str, int] = {stage: 0 for stage in _COUNTER_STAGES}
_LIVE_PUBDATE_LOCK = threading.Lock()
_LIVE_PUBDATE_STATS: dict[str, dict] = {}


def record_live_pubdate(domain: str, pub_date_source: str | None) -> None:
    """Track share of live search results carrying a published_date per publisher domain."""
    key = (domain or "unknown").lower().removeprefix("www.")[:80]
    with _LIVE_PUBDATE_LOCK:
        bucket = _LIVE_PUBDATE_STATS.setdefault(
            key,
            {"total": 0, "with_date": 0, "by_source": {"tavily": 0, "url_pattern": 0, "text": 0}},
        )
        bucket["total"] += 1
        if pub_date_source:
            bucket["with_date"] += 1
            if pub_date_source in bucket["by_source"]:
                bucket["by_source"][pub_date_source] += 1


def get_live_pubdate_counters() -> dict[str, dict]:
    """Return per-source live published_date coverage counters (no claim/article text)."""
    with _LIVE_PUBDATE_LOCK:
        out: dict[str, dict] = {}
        for dom, info in _LIVE_PUBDATE_STATS.items():
            tot = info["total"]
            out[dom] = {
                "total": tot,
                "with_date": info["with_date"],
                "share_with_date": round(info["with_date"] / tot, 4) if tot else 0.0,
                "by_source": dict(info["by_source"]),
            }
        return out


def reset_live_pubdate_counters() -> None:
    """Reset per-source live pub-date counters (for tests)."""
    with _LIVE_PUBDATE_LOCK:
        _LIVE_PUBDATE_STATS.clear()


def record_validation_rejection(stage: str) -> None:
    """Increment a diagnostic validation/disagreement counter (no claim or payload text)."""
    with _COUNTER_LOCK:
        _VALIDATION_REJECTION_COUNTS[stage] = _VALIDATION_REJECTION_COUNTS.get(stage, 0) + 1


def get_validation_rejection_counters() -> dict[str, int]:
    """Return a snapshot of per-stage validation and disagreement counts."""
    with _COUNTER_LOCK:
        return dict(_VALIDATION_REJECTION_COUNTS)


def reset_validation_rejection_counters() -> None:
    """Reset diagnostic counters (for tests)."""
    with _COUNTER_LOCK:
        for stage in _COUNTER_STAGES:
            _VALIDATION_REJECTION_COUNTS[stage] = 0


class CallBudget:
    """Caps outbound calls per verification request."""

    def __init__(self, max_calls: int = 2):
        self.max_calls = max(0, max_calls)
        self.used = 0

    @property
    def remaining(self) -> int:
        return max(0, self.max_calls - self.used)

    def try_consume(self) -> bool:
        if self.used >= self.max_calls:
            return False
        self.used += 1
        return True


class GeminiCallBudget(CallBudget):
    """Caps Gemini API calls per verification request (at most 2 by default)."""


class ExtractBudget(CallBudget):
    """Caps Tavily /extract API calls per verification request."""

    def __init__(self, max_calls: int = 1):
        super().__init__(max_calls=max_calls)
