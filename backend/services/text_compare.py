"""Pure text-comparison helpers for headline matching (no I/O).

A claim "matches" a published headline only when the wording is close AND the key details agree.
These helpers measure the wording (containment) and extract the details (numbers, people, outcome,
negation, explicit dates, places) so that differences can be named.
"""
from __future__ import annotations

import re
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation

from services.claim_understanding import _MONTH_PATTERN, resolve_temporal_expression
from services.entities import agencies_in, ambiguous_surnames, canonical_text, resolve_people, surname_of
from services.gazetteer import compare_places_with_fallback, extract_place_from_text
from services.slot_comparison import (
    _OD_STOPWORDS,
    _OUTCOME_OPPOSITE_PAIRS,
    _stem_word_simple,
    _words_match_open,
)

_TOKEN_RE = re.compile(r"@[a-z_]+|[^\W\d_]{2,}")
_NEGATION_WORDS = frozenset({
    "not", "no", "never", "none", "hindi", "wala", "walang", "di", "cannot", "without", "nor",
})
_NEGATION_CONTRACTION_RE = re.compile(r"\b\w+n['’]t\b", re.IGNORECASE)
_EXTRA_OUTCOME_PAIRS: tuple[tuple[set[str], set[str]], ...] = (
    ({"raises", "raise", "raised", "hikes", "hike", "hiked", "increase", "increases", "increased", "rises", "rose"},
     {"lowers", "lower", "lowered", "cuts", "cut", "decrease", "decreases", "decreased", "drops", "dropped", "falls", "fell"}),
    ({"wins", "win", "won", "victory"}, {"loses", "lose", "lost", "defeat", "defeated"}),
    ({"convicted", "conviction"}, {"acquitted", "acquittal"}),
    ({"opens", "opened", "opening", "begins", "began", "begin"}, {"closes", "closed", "closing", "ends", "ended", "end"}),
    ({"confirms", "confirmed", "confirm"}, {"denies", "denied", "deny", "refutes", "refuted"}),
    ({"allows", "allowed", "allow", "permits", "lifts", "lifted"}, {"bans", "banned", "ban", "prohibits", "blocks", "blocked"}),
    ({"supports", "support", "backs", "back", "favors"}, {"opposes", "oppose", "opposed"}),
)
_ALL_OUTCOME_PAIRS = tuple(_OUTCOME_OPPOSITE_PAIRS) + _EXTRA_OUTCOME_PAIRS
_OUTCOME_WORDS = frozenset().union(*(pos | neg for pos, neg in _ALL_OUTCOME_PAIRS))
_DETAIL_WORDS = _OUTCOME_WORDS | _NEGATION_WORDS

_DATE_CHUNK_RE = re.compile(
    rf"\b(?:(?:{_MONTH_PATTERN})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?|\d{{1,2}}\s+(?:{_MONTH_PATTERN})\.?(?:,?\s+\d{{4}})?"
    rf"|\d{{4}}-\d{{1,2}}-\d{{1,2}}|\d{{1,2}}[/-]\d{{1,2}}[/-]\d{{2,4}})\b",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9@])(\d[\d,]*(?:\.\d+)?)\s*(%|percent|porsyento|thousand|libo|million|milyon|billion|bilyon|trillion|trilyon)?",
    re.IGNORECASE,
)
_CURRENCY_PREFIX_RE = re.compile(r"(?<![A-Za-z])(?:PHP|Php|P|₱)\s*(?=\d)")
_SCALE = {
    "thousand": Decimal(10) ** 3, "libo": Decimal(10) ** 3,
    "million": Decimal(10) ** 6, "milyon": Decimal(10) ** 6,
    "billion": Decimal(10) ** 9, "bilyon": Decimal(10) ** 9,
    "trillion": Decimal(10) ** 12, "trilyon": Decimal(10) ** 12,
}
_AUXILIARY_WORDS = frozenset({
    "does", "did", "do", "has", "have", "had", "can", "could", "should", "would", "its", "his", "her", "their",
    "new", "says", "say", "amid", "over", "into", "than", "then", "also", "just", "now", "very", "more", "most",
})
_SENTENCE_STARTERS = frozenset({"this", "that", "these", "those", "there", "here", "what", "when", "where", "which",
                                "while", "after", "before", "with", "from"})
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def content_tokens(text: str) -> list[str]:
    """Distinct meaning-bearing tokens: aliases/titles normalized, stopwords and numbers removed."""
    out: list[str] = []
    undated = _DATE_CHUNK_RE.sub(" ", str(text or ""))  # dates are compared separately
    for tok in _TOKEN_RE.findall(canonical_text(undated)):
        if tok in _OD_STOPWORDS or tok in _AUXILIARY_WORDS:
            continue
        if tok not in out:
            out.append(tok)
    return out


def containment(claim: str, published: str, ignore: frozenset[str] | set[str] = frozenset()) -> float:
    """Share of the claim's content tokens found in the published text (synonyms and stems allowed)."""
    ignore_stems = {_stem_out(w) for w in ignore}
    claim_toks = [t for t in content_tokens(claim) if t not in ignore and _stem_out(t) not in ignore_stems]
    if not claim_toks:
        return 0.0
    pub_toks = set(content_tokens(published))
    pub_stems = {_stem_word_simple(t) for t in pub_toks} | {_stem_out(t) for t in pub_toks}
    hits = sum(
        1 for tok in claim_toks
        if tok in pub_toks or _stem_out(tok) in pub_stems or _words_match_open(tok, pub_toks, pub_stems)
    )
    return hits / len(claim_toks)


def detail_containment(claim: str, published: str) -> float:
    """Containment ignoring outcome and negation words, which are judged separately as differences."""
    return containment(claim, published, ignore=_DETAIL_WORDS)


def focus_text(claim: str, max_words: int = 40) -> str:
    """The text to match: the whole claim when short, otherwise its first two sentences."""
    text = " ".join(str(claim or "").split())
    if len(text.split()) <= max_words:
        return text
    sentences = [s for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    return " ".join(sentences[:2])[:400] if sentences else text[:400]


def _canonical_number(raw: str, unit: str | None) -> str | None:
    try:
        value = Decimal(raw.replace(",", ""))
    except InvalidOperation:
        return None
    unit_l = (unit or "").lower()
    if unit_l in {"%", "percent", "porsyento"}:
        return f"{value.normalize():f}%"
    if unit_l in _SCALE:
        value = value * _SCALE[unit_l]
    elif "." not in raw and "," not in raw and 1900 <= value <= 2099:
        return None  # a bare year is a date, handled elsewhere
    return f"{value.normalize():f}"


def numbers(text: str) -> set[str]:
    """Canonical numbers in text (dates removed; 4 billion == 4000000000; % kept distinct)."""
    cleaned = _DATE_CHUNK_RE.sub(" ", str(text or ""))
    cleaned = _CURRENCY_PREFIX_RE.sub(" ", cleaned)
    found: set[str] = set()
    for match in _NUMBER_RE.finditer(cleaned):
        number = _canonical_number(match.group(1), match.group(2))
        if number is not None:
            found.add(number)
    return found


def negated(text: str) -> bool:
    folded = str(text or "").casefold()
    if _NEGATION_CONTRACTION_RE.search(folded):
        return True
    return any(tok in _NEGATION_WORDS for tok in re.findall(r"[^\W\d_]+", folded))


def _word_set(text: str) -> set[str]:
    return set(re.findall(r"[^\W\d_]{2,}", str(text or "").casefold()))


def _stem_out(word: str) -> str:
    w = word.casefold()
    for suffix in ("ing", "ed", "es", "s", "e"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 4:
            return w[: -len(suffix)]
    return w


def _stem_map(text: str) -> dict[str, str]:
    """stem -> an original word, for every word of text."""
    return {_stem_out(w): w for w in sorted(_word_set(text))}


def _covered_title(claim: str, title: str) -> str:
    """The title up to the last word the claim also uses (the whole title when the claim reaches its end)."""
    claim_stems = {_stem_out(w) for w in _word_set(claim) if w not in _NEGATION_WORDS}
    words = str(title or "").split()
    last = -1
    for position, word in enumerate(words):
        for token in re.findall(r"[^\W\d_]{2,}", word.casefold()):
            if token not in _NEGATION_WORDS and _stem_out(token) in claim_stems:
                last = position
    return " ".join(words[: last + 1]) if last >= 0 else str(title or "")


def unsupported_outcome_words(claim: str, published: str) -> list[str]:
    """Outcome words (approved, closes, wins ...) the claim states that the published text never mentions.

    A claim can share almost every word with a headline and still swap the one word that matters;
    wording similarity alone must therefore not approve it.
    """
    outcome_stems = {_stem_out(w) for w in _OUTCOME_WORDS}
    pub_map = _stem_map(published)
    pub_words = set(pub_map.values())
    pub_stems = set(pub_map) | {_stem_word_simple(w) for w in pub_words}
    missing = []
    for stem, word in _stem_map(claim).items():
        if stem in outcome_stems and stem not in pub_map and not _words_match_open(word, pub_words, pub_stems):
            missing.append(word)
    return sorted(missing)


def shared_named_entity(claim: str, published: str) -> bool:
    """True when claim and published text share a person, agency, place or capitalized name."""
    if set(resolve_people(claim)) & set(resolve_people(published)):
        return True
    if agencies_in(claim) & agencies_in(published):
        return True
    place_c, _ = extract_place_from_text(claim)
    place_p, _ = extract_place_from_text(published)
    if place_c != "unknown" and place_p != "unknown" and place_c.casefold() == place_p.casefold():
        return True
    pub_words = _word_set(published)
    words = claim.split()
    for index, word in enumerate(words):
        bare = re.sub(r"[^\w'’-]", "", word)
        if bare.casefold() not in pub_words:
            continue
        if bare.isupper() and len(bare) >= 3:  # acronym such as NFA, DOH, PNP
            return True
        if len(bare) >= 4 and bare[:1].isupper() and bare.casefold() not in _SENTENCE_STARTERS                 and bare.casefold() not in _OD_STOPWORDS and bare.casefold() not in _AUXILIARY_WORDS:
            return True
    return False


def same_story(claim: str, published_title: str, published_body: str = "") -> bool:
    """Same event: a shared named entity, or near-identical wording over at least four tokens."""
    published = f"{published_title} {published_body}".strip()
    if shared_named_entity(claim, published):
        return True
    return len(content_tokens(claim)) >= 4 and detail_containment(claim, published_title) >= 0.8


def _period_bounds(resolved: str) -> tuple[date, date] | None:
    """First and last day of a resolved claim period ('2022', '2026-11', '2026-11-05')."""
    try:
        if len(resolved) == 4:
            return date(int(resolved), 1, 1), date(int(resolved), 12, 31)
        if len(resolved) == 7:
            year, month = int(resolved[:4]), int(resolved[5:7])
            nxt = date(year + (month == 12), month % 12 + 1, 1)
            return date(year, month, 1), nxt - timedelta(days=1)
        day = date.fromisoformat(resolved)
        return day, day
    except ValueError:
        return None


# How long after the period a report may still be "the report of it" (a longer gap is another story).
_LATE_REPORT_DAYS = {4: 90, 7: 60, 10: 120}


def diff_details(
    claim: str,
    published_title: str,
    published_body: str = "",
    today: date | None = None,
    published_date: str | None = None,
) -> list[dict]:
    """Named differences between a claim and a published headline (+ lead).

    Each item: {"field", "claim_value", "published_value"}. An empty published_value means the claim
    states something the published text does not mention ("unverified"), which is not a conflict.
    """
    published = f"{published_title} {published_body}".strip()
    diffs: list[dict] = []

    # numbers
    claim_nums, pub_nums = numbers(claim), numbers(published)
    missing = sorted(claim_nums - pub_nums)
    if missing:
        extra = sorted(pub_nums - claim_nums)
        diffs.append({"field": "number", "claim_value": ", ".join(missing),
                      "published_value": ", ".join(extra) if pub_nums else ""})

    # people
    claim_people, pub_people = resolve_people(claim), resolve_people(published)
    if claim_people and pub_people and not (set(claim_people) & set(pub_people)):
        diffs.append({"field": "person", "claim_value": ", ".join(claim_people.values()),
                      "published_value": ", ".join(pub_people.values())})

    # a headline that names only a shared surname ("Duterte") cannot confirm which family member the claim means
    if claim_people and not pub_people:
        published_words = _word_set(published)
        for canonical in claim_people.values():
            surname = surname_of(canonical)
            if surname in ambiguous_surnames() and surname in published_words:
                diffs.append({"field": "person", "claim_value": canonical, "published_value": ""})
                break

    # outcome (opposite verbs/states), compared by word stem so "rejects" matches "rejected"
    claim_words, pub_words = _stem_map(claim), _stem_map(published)
    found_outcome = False
    for pos, neg in _ALL_OUTCOME_PAIRS:
        pos_s, neg_s = {_stem_out(w) for w in pos}, {_stem_out(w) for w in neg}
        for mine, theirs in ((pos_s, neg_s), (neg_s, pos_s)):
            if (claim_words.keys() & mine) and (pub_words.keys() & theirs) \
                    and not (claim_words.keys() & theirs) and not (pub_words.keys() & mine):
                diffs.append({"field": "outcome",
                              "claim_value": claim_words[sorted(claim_words.keys() & mine)[0]],
                              "published_value": pub_words[sorted(pub_words.keys() & theirs)[0]]})
                found_outcome = True
                break
        if found_outcome:
            break

    # negation (title only: lead paragraphs contain incidental "no"/"not"). Only the part of the title the
    # claim covers counts, so a copied half-headline is not flagged for a "not" in the part left out.
    claim_neg, title_neg = negated(claim), negated(_covered_title(claim, published_title))
    if claim_neg != title_neg:
        diffs.append({"field": "negation",
                      "claim_value": "negated" if claim_neg else "affirmative",
                      "published_value": "negated" if title_neg else "affirmative"})

    # explicit calendar day
    ref = today or date.today()
    _, claim_day, claim_prec, _ = resolve_temporal_expression(claim, ref)
    _, pub_day, pub_prec, _ = resolve_temporal_expression(published, ref)
    if claim_day and pub_day and claim_prec == "day" and pub_prec == "day" and claim_day != pub_day:
        diffs.append({"field": "date", "claim_value": claim_day, "published_value": pub_day})

    # a stated year / month / day that the headline's own publication date contradicts ("... in 2022" vs a 2026 report)
    if claim_day and published_date and not any(d["field"] == "date" for d in diffs):
        bounds = _period_bounds(claim_day)
        published = _parse_day(published_date)
        if bounds and published and claim_day[:4] not in published_text_years(published_title, published_body):
            if published > bounds[1] + timedelta(days=_LATE_REPORT_DAYS.get(len(claim_day), 90)):
                diffs.append({"field": "date", "claim_value": claim_day, "published_value": published.isoformat()})

    # place: a place the claim names must be the headline's place (or contain/be contained by it)
    claim_place, _ = extract_place_from_text(claim)
    if claim_place != "unknown" and claim_place.casefold() not in f"{published_title} {published_body}".casefold():
        pub_place, _ = extract_place_from_text(f"{published_title} {published_body}")
        status = (
            compare_places_with_fallback(claim_place, pub_place, article_text=f"{published_title} {published_body}")["status"]
            if pub_place != "unknown" else "unknown"
        )
        if status not in {"match", "contained"}:
            diffs.append({"field": "place", "claim_value": claim_place,
                          "published_value": pub_place if pub_place != "unknown" else ""})

    return diffs


def _parse_day(value: str | None) -> date | None:
    try:
        return date.fromisoformat(str(value)[:10]) if value else None
    except ValueError:
        return None


def published_text_years(title: str, body: str) -> str:
    """Resolved-period strings that the published text itself names (years), to avoid false date conflicts."""
    years = set(re.findall(r"\b(?:19|20)\d{2}\b", f"{title} {body}"))
    return " ".join(sorted(years))
