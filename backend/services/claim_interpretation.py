"""Turn informal text (Taglish, typos, slang, odd spacing) into a clear claim the pipeline can search and match.

Three pieces, all deterministic and offline:
  normalize_informal   fixes common typos / spacing ("tommorow", "naka kulong") before analysis
  classify_kind        decides what sort of claim it is (event, ongoing state, scheduled announcement ...)
  ground_canonical     checks a model-written clear rewrite against the original: it may not add people,
                       numbers or places the user never wrote, nor flip the meaning
"""
from __future__ import annotations

import re
from datetime import date

from services.entities import agencies_in, fold, resolve_people, surname_of
from services.gazetteer import compare_places_with_fallback, extract_place_from_text

CLAIM_KINDS = ("event", "ongoing_state", "scheduled_announcement", "person_status", "statistic", "quote", "policy")

# ---------- informal text normalization ----------

_TYPO_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b(?:tommorow|tomorow|tommorrow|tomorrw|tomrw|tmrw|tmrrw|tmmrw|tom'w)\b", re.I), "tomorrow"),
    (re.compile(r"\b(?:2day|todai|todya)\b", re.I), "today"),
    (re.compile(r"\b(?:2nite|tonite)\b", re.I), "tonight"),
    (re.compile(r"\b(?:yesterdy|yestarday|yesturday)\b", re.I), "yesterday"),
    # Tagalog prefix written apart from its root: "naka kulong", "naka confine"
    (re.compile(r"\bnaka[\s-]+(?=[a-z]{4,}\b)", re.I), "naka"),
    # all spellings of "jailed" collapse to the form the status vocabulary knows
    (re.compile(r"\b(?:nakakulong|nakukulong|nakulong|nakakulung|nakulung)\b", re.I), "nakulong"),
    (re.compile(r"\bnag[\s-]+(?=(?:resign|bitiw|announce|suspend|declare)\b)", re.I), "nag-"),
    (re.compile(r"\bwlang\s+pasok\b|\bwlng\s+pasok\b|\bwalang\s+pasok\b", re.I), "walang pasok"),
    (re.compile(r"\bclass(?:es)?\s+suspension(?:s)?\b", re.I), "class suspension"),
    (re.compile(r"\bsuspended\s+class(?:es)?\b", re.I), "class suspension"),
]
_REPEATED_LETTERS_RE = re.compile(r"([^\W\d_])\1{2,}")


def normalize_informal(text: str) -> str:
    """Fix typos and spacing without changing meaning. Idempotent; never adds words."""
    out = str(text or "")
    for pattern, replacement in _TYPO_RULES:
        out = pattern.sub(replacement, out)
    out = _REPEATED_LETTERS_RE.sub(r"\1\1", out)  # "sooo" -> "soo"
    return " ".join(out.split())


# ---------- claim kind ----------

_CLASS_WORDS = r"(?:classes|class|klase|pasok|school|schools|work|trabaho|offices?|opisina)"
_SCHEDULE_RE = re.compile(
    rf"\b(?:no|walang|wala(?:ng)?|cancel(?:led|ed)?|suspend(?:ed)?|suspension(?:\s+of)?)\s+{_CLASS_WORDS}\b"
    r"|\b(?:class|work)\s+suspension\b|\bwalang\s+pasok\b"
    r"|\b(?:brownout|power\s+interruption|water\s+interruption|road\s+closure|number\s+coding|liquor\s+ban|"
    r"holiday|curfew|lockdown|walang\s+tubig|walang\s+kuryente)\b",
    re.IGNORECASE,
)
_RELATIVE_DAY_RE = re.compile(
    r"\b(?:today|tomorrow|tonight|bukas|ngayon|ngayong\s+araw|mamaya|sa\s+lunes|monday|tuesday|wednesday|"
    r"thursday|friday|saturday|sunday|sa\s+(?:martes|miyerkules|huwebes|biyernes|sabado|linggo))\b",
    re.IGNORECASE,
)
_ONGOING_RE = re.compile(
    r"\b(?:still|pa\s+rin|pa\s+din|hanggang\s+ngayon|until\s+now|remains?|nananatili|"
    r"is\s+(?:detained|jailed|closed|open|under)|nakulong|detained|jailed|imprisoned|in\s+custody|"
    r"in\s+detention|sarado)\b",
    re.IGNORECASE,
)


_STATE_RE = re.compile(
    r"\b(?:nakulong|nasa\s+kulungan|detained|jailed|imprisoned|in\s+custody|in\s+detention|under\s+arrest|"
    r"nasa\s+ospital|na-?ospital|hospitalized|confined|comatose|critically\s+ill)\b",
    re.IGNORECASE,
)


def classify_kind(text: str, claim_type: str, *, resolved_date: str | None = None, is_present_tense: bool = False) -> str:
    """What sort of claim this is. Code-decided (a model hint can only refine 'event')."""
    t = str(text or "")
    if _SCHEDULE_RE.search(t) and (resolved_date or _RELATIVE_DAY_RE.search(t)):
        return "scheduled_announcement"
    if claim_type in {"statistic", "quote", "policy"}:
        return claim_type
    if claim_type == "person_status":
        # Being detained / hospitalized is a continuing state; death or resignation is an event.
        return "ongoing_state" if _STATE_RE.search(t) else "person_status"
    if is_present_tense and _ONGOING_RE.search(t):
        return "ongoing_state"
    return "event"


# ---------- canonical claim grounding ----------

def _original_places(original: str) -> str:
    place, _ = extract_place_from_text(original)
    return place


def ground_canonical(canonical: str, original: str, *, kind: str = "event") -> bool:
    """True when the rewrite adds nothing the user did not write and keeps the meaning.

    Checks: length; numbers are a subset of the original's; every known person (or surname) and every place
    in the rewrite appears in the original; negation is unchanged (class-suspension phrasing excepted).
    """
    from services.text_compare import negated, numbers  # lazy: text_compare imports claim_understanding

    canonical = " ".join(str(canonical or "").split())
    if not canonical or len(canonical) > 300:
        return False
    original_fold = fold(original)
    if not numbers(canonical) <= numbers(original):
        return False
    for pid, name in resolve_people(canonical).items():
        if pid not in resolve_people(original) and surname_of(name) not in original_fold.split():
            return False
    place, _ = extract_place_from_text(canonical)
    if place != "unknown":
        if fold(place) not in original_fold:
            original_place = _original_places(original)
            ok = original_place != "unknown" and compare_places_with_fallback(
                place, original_place, article_text=original)["status"] in {"match", "contained"}
            if not ok:
                return False
    if kind != "scheduled_announcement" and negated(canonical) != negated(original):
        return False
    return not _invented_names(canonical, original)


# Capitalized words a rewrite may add without introducing a new person, place or organization.
_ALLOWED_CAPITALIZED = frozenset({
    "the", "there", "it", "is", "are", "was", "were", "no", "not", "former", "current", "president", "vice", "senator",
    "governor", "mayor", "secretary", "congressman", "representative", "city", "province", "municipality", "republic",
    "philippines", "classes", "class", "schools", "school", "work", "offices", "office", "department", "metro", "all",
    "january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november",
    "december", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "in", "on", "at", "of",
})


def _invented_names(canonical: str, original: str) -> list[str]:
    """Capitalized words in the rewrite that the user never wrote (new people, places, organizations)."""
    original_words = set(re.findall(r"[^\W\d_]+", fold(original)))
    known_person_words: set[str] = set()
    original_people = resolve_people(original)
    for pid, name in resolve_people(canonical).items():
        # "Duterte" -> "Rodrigo Duterte", or the alias "vp sara" -> "Sara Duterte": the same person, written fully
        if surname_of(name) in original_words or pid in original_people:
            known_person_words.update(fold(name).split())
    agencies_ok = agencies_in(canonical) <= agencies_in(original)
    invented = []
    for word in re.findall(r"\b[A-Z][A-Za-zÀ-ɏ'\-]+\b", canonical):
        low = fold(word)
        if not low or low in original_words or low in _ALLOWED_CAPITALIZED or low in known_person_words:
            continue
        if agencies_ok and word.isupper() and word.lower() in {k for k in agencies_in(canonical)}:
            continue
        invented.append(word)
    return invented


def clean_key_terms(terms: list[str] | None, limit: int = 6) -> list[str]:
    out: list[str] = []
    for term in terms or []:
        cleaned = " ".join(re.sub(r"[^\w\s'\-./]", " ", str(term)).split())[:40]
        if len(cleaned) >= 2 and cleaned.casefold() not in {t.casefold() for t in out}:
            out.append(cleaned)
        if len(out) >= limit:
            break
    return out


def deterministic_canonical(text: str, *, kind: str, where: str, resolved_date: str | None) -> str:
    """Best offline rewrite: the corrected text, or a plain sentence for class-suspension announcements."""
    corrected = normalize_informal(text)
    if kind == "scheduled_announcement" and re.search(rf"\b(?:no|walang)\s+{_CLASS_WORDS}\b|class suspension", corrected, re.I):
        parts = ["Classes are suspended"]
        if where:
            parts.append(f"in {where}")
        if resolved_date and re.fullmatch(r"\d{4}-\d{2}-\d{2}", resolved_date):
            d = date.fromisoformat(resolved_date)
            parts.append(f"on {d:%B} {d.day}, {d.year}")
        return " ".join(parts)
    return corrected
