"""Shared entity normalization: titles, agency aliases, and known-person alias resolution.

Titles (VP, Sen., Pangulong ...) qualify a person; they are never an entity that must
appear verbatim. Known people resolve to a stable id from data/officeholders.json["people"].
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from config import settings

# Variant -> canonical title phrase. Multi-word variants are matched before single words.
TITLE_ALIASES: dict[str, str] = {
    "vice president": "vice president", "vice-president": "vice president", "vp": "vice president",
    "bise presidente": "vice president", "bise-presidente": "vice president",
    "president": "president", "pres": "president", "pangulo": "president", "pangulong": "president",
    "presidente": "president",
    "senator": "senator", "sen": "senator", "senador": "senator",
    "secretary": "secretary", "sec": "secretary", "kalihim": "secretary",
    "governor": "governor", "gov": "governor", "gobernador": "governor",
    "representative": "representative", "rep": "representative", "cong": "representative",
    "congressman": "representative", "congresswoman": "representative",
    "mayor": "mayor", "alkalde": "mayor",
}
_CANONICAL_TITLES = frozenset(TITLE_ALIASES.values())
_NAME_SUFFIXES = frozenset({"jr", "sr", "ii", "iii", "iv"})
_NAME_PARTICLES = frozenset({"si", "ni", "kay", "former", "dating", "the"})

# Canonical acronym -> (case-sensitive display forms, full-name variants)
AGENCY_ALIASES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "doh": (("DOH",), ("department of health",)),
    "deped": (("DepEd", "DEPED"), ("department of education",)),
    "dswd": (("DSWD",), ("department of social welfare and development", "department of social welfare")),
    "dpwh": (("DPWH",), ("department of public works and highways", "department of public works")),
    "dilg": (("DILG",), ("department of the interior and local government", "department of the interior")),
    "da": (("DA",), ("department of agriculture",)),
    "dole": (("DOLE",), ("department of labor and employment",)),
    "doj": (("DOJ",), ("department of justice",)),
    "dfa": (("DFA",), ("department of foreign affairs",)),
    "dotr": (("DOTr", "DOTR"), ("department of transportation",)),
    "comelec": (("Comelec", "COMELEC"), ("commission on elections",)),
    "pnp": (("PNP",), ("philippine national police",)),
    "afp": (("AFP",), ("armed forces of the philippines",)),
    "bsp": (("BSP",), ("bangko sentral ng pilipinas", "central bank of the philippines")),
    "pagasa": (("PAGASA", "Pagasa"), ("philippine atmospheric geophysical and astronomical services administration",)),
    "phivolcs": (("Phivolcs", "PHIVOLCS"), ("philippine institute of volcanology and seismology",)),
    "who": (("WHO",), ("world health organization",)),
    "un": (("UN",), ("united nations",)),
    "philhealth": (("PhilHealth", "PHILHEALTH", "Philhealth"), ("philippine health insurance corporation",)),
}


def fold(text: str) -> str:
    """Casefold, strip accents and punctuation, collapse whitespace."""
    decomposed = unicodedata.normalize("NFKD", str(text or ""))
    ascii_text = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned = re.sub(r"[^\w\s]", " ", ascii_text.casefold())
    return " ".join(cleaned.split())


_TITLE_VARIANTS = sorted(TITLE_ALIASES, key=len, reverse=True)
_TITLE_RE = re.compile(r"\b(?:" + "|".join(re.escape(fold(v)) for v in _TITLE_VARIANTS) + r")\b")


def canonicalize_titles(folded: str) -> str:
    """Replace title variants in already-folded text with their canonical phrase."""
    return _TITLE_RE.sub(lambda m: TITLE_ALIASES.get(m.group(0), m.group(0)), folded)


def normalize_phrase(text: str) -> str:
    return " ".join(canonicalize_titles(fold(text)).split())


def strip_titles(text: str) -> str:
    """Folded text with all title phrases removed."""
    out = _TITLE_RE.sub(" ", fold(text))
    return " ".join(out.split())


def is_title(text: str) -> bool:
    return normalize_phrase(text) in _CANONICAL_TITLES


def person_tokens(text: str) -> set[str]:
    """Name tokens with titles, particles and generational suffixes removed."""
    return {t for t in strip_titles(text).split() if t not in _NAME_SUFFIXES and t not in _NAME_PARTICLES and len(t) > 1}


def name_suffix(text: str) -> str:
    toks = fold(text).split()
    return toks[-1] if toks and toks[-1] in _NAME_SUFFIXES else ""


@lru_cache(maxsize=4)
def _people_index(cache_key: int) -> tuple[tuple[str, str, str], ...]:
    people = (settings.OFFICEHOLDERS or {}).get("people") or {}
    rows: list[tuple[str, str, str]] = []
    for pid, info in people.items():
        canonical = str(info.get("canonical") or pid)
        for alias in [canonical, *(info.get("aliases") or [])]:
            key = normalize_phrase(alias)
            if key:
                rows.append((key, str(pid), canonical))
    rows.sort(key=lambda r: len(r[0]), reverse=True)
    return tuple(rows)


def _index() -> tuple[tuple[str, str, str], ...]:
    return _people_index(id(settings.OFFICEHOLDERS))


def resolve_people(text: str) -> dict[str, str]:
    """Return {person_id: canonical} for every known person alias present in text."""
    padded = f" {normalize_phrase(text)} "
    found: dict[str, str] = {}
    for key, pid, canonical in _index():
        if pid not in found and f" {key} " in padded:
            found[pid] = canonical
    return found


def resolve_person(text: str) -> tuple[str, str] | None:
    """Resolve the longest known-person alias in text to (person_id, canonical name)."""
    padded = f" {normalize_phrase(text)} "
    for key, pid, canonical in _index():
        if f" {key} " in padded:
            return pid, canonical
    return None


def surname_of(canonical: str) -> str:
    tokens = [t for t in fold(canonical).split() if t not in _NAME_SUFFIXES]
    return tokens[-1] if tokens else ""


def ambiguous_surnames() -> frozenset[str]:
    """Surnames shared by two or more known people (duterte, marcos, aquino ...)."""
    people = (settings.OFFICEHOLDERS or {}).get("people") or {}
    counts: dict[str, int] = {}
    for info in people.values():
        surname = surname_of(str(info.get("canonical") or ""))
        if surname:
            counts[surname] = counts.get(surname, 0) + 1
    return frozenset(s for s, n in counts.items() if n >= 2)


def canonical_text(text: str) -> str:
    """Folded text where every known-person alias becomes '@person_id' and title words are removed.

    "VP Sara", "Vice President Sara Duterte" and "Inday Sara" all become "@sara_duterte", so two
    mentions of the same person compare equal regardless of the alias used.
    """
    out = f" {normalize_phrase(text)} "
    for key, pid, _canonical in _index():
        marker = f" @{pid} "
        while f" {key} " in out:
            out = out.replace(f" {key} ", marker)
    out = _TITLE_RE.sub(" ", out)
    return " ".join(out.split())


def agencies_in(text: str) -> set[str]:
    """Agencies named in text: case-sensitive acronyms or full names."""
    raw = str(text or "")
    folded = f" {fold(raw)} "
    out: set[str] = set()
    for key, (acronyms, names) in AGENCY_ALIASES.items():
        if any(re.search(rf"(?<![\w-]){re.escape(a)}(?![\w-])", raw) for a in acronyms):
            out.add(key)
        elif any(f" {n} " in folded for n in names):
            out.add(key)
    return out


def agency_key(entity: str) -> str | None:
    folded = fold(entity)
    for key, (acronyms, names) in AGENCY_ALIASES.items():
        if folded == key or folded in {fold(a) for a in acronyms} or folded in names:
            return key
    return None


def entity_matches(entity: str, article_text: str) -> bool:
    """Alias-aware check that an entity (agency, person, name, phrase) is present in article text."""
    ent_norm = normalize_phrase(entity)
    if not ent_norm:
        return True
    art_norm = f" {normalize_phrase(article_text)} "
    if f" {ent_norm} " in art_norm:
        return True
    agency = agency_key(entity)
    if agency:
        return agency in agencies_in(article_text)
    person = resolve_person(entity)
    if person and person[0] in resolve_people(article_text):
        return True
    toks = person_tokens(entity)
    return bool(toks) and all(f" {t} " in art_norm for t in toks)
