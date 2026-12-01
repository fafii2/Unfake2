"""Deterministic code verdict decision table, source independence, COI, and staleness rules (Phase F.1)."""
from __future__ import annotations

import re
import threading
import unicodedata
from datetime import date, datetime
from typing import Any
from urllib.parse import urlparse

from config import settings
from services.budget import record_validation_rejection
from services.claim_understanding import ClaimType, ClaimUnderstanding, compute_is_present_tense
from services.gazetteer import resolve_place
from services.slot_comparison import check_open_domain_anchors, classify_event_type

_WIRE_PATTERNS = (
    re.compile(r"\(\s*pna\s*\)", re.IGNORECASE),
    re.compile(r"\(\s*afp\s*\)", re.IGNORECASE),
    re.compile(r"\(\s*ap\s*\)", re.IGNORECASE),
    re.compile(r"\(\s*reuters\s*\)", re.IGNORECASE),
    re.compile(r"\bphilippine news agency\b", re.IGNORECASE),
    re.compile(r"\bvia\s+tsek\.ph\b", re.IGNORECASE),
)

_MONTH_NAMES = {
    1: ("january", "jan", "enero", "ene"),
    2: ("february", "feb", "pebrero", "peb"),
    3: ("march", "mar", "marso"),
    4: ("april", "apr", "abril", "abr"),
    5: ("may", "mayo"),
    6: ("june", "jun", "hunyo", "hun"),
    7: ("july", "jul", "hulyo", "hul"),
    8: ("august", "aug", "agosto", "ago"),
    9: ("september", "sep", "sept", "setyembre", "septyembre", "set"),
    10: ("october", "oct", "oktubre", "okt"),
    11: ("november", "nov", "nobyembre", "nob"),
    12: ("december", "dec", "disyembre", "dis"),
}

_PLACE_STOPWORDS = {"city", "municipality", "province", "region", "of", "the", "del", "de", "la", "las", "san", "sta", "santa"}
_NAME_STOPWORDS = {"president", "pres", "pangulong", "senator", "sen", "governor", "gov", "mayor", "vice", "vp", "si", "ni", "kay"}
_EXPLICIT_TIME_MARKER_RE = re.compile(
    r"\b(?:ngayon|ngayong\s+araw|today|now|currently|kasalukuyan|kasalukuyang|kahapon|yesterday|bukas|tomorrow|"
    r"kamakailan|recently|this\s+(?:week|month|year)|nitong|noong|19\d{2}|20[0-3]\d)\b",
    re.IGNORECASE,
)
_TIME_SENSITIVE_MARKER_RE = re.compile(
    r"\b(?:price|presyo|halaga|inflation|gdp|unemployment|budget|salary|minimum\s+wage|sahod|toll\s+fee|fare|"
    r"pamasahe|in\s+force|effective\s+until|ongoing|libreng\s+sakay|republic\s+act|ra\s+\d+|executive\s+order|"
    r"eo\s+\d+|current\s+(?:president|secretary|mayor|governor|chair))\b",
    re.IGNORECASE,
)
_COI_CONDUCT_RE = re.compile(
    r"\b(?:manipulat\w*|rigg\w*|tamper\w*|corrupt\w*|anomal\w*|irregularit\w*|overpric\w*|kickback\w*|"
    r"ghost\s+project\w*|mishandl\w*|misus\w*|embezzl\w*|stole|theft|fraud\w*|scam\w*|exonerat\w*|"
    r"clear(?:ed|s)?\s+(?:itself|officials)|audit\s+(?:pass|clean|fail)|performance\s+rating|"
    r"approval\s+rating|record[\s-]high|nangunguna|mahusay|palpak|dinaya|daya|anomalya|katiwalian|"
    r"kurapsyon|binulsa|ibinulsa)\b",
    re.IGNORECASE,
)
_AGENCY_DOMAIN_ALIASES: dict[str, tuple[str, ...]] = {
    "comelec.gov.ph": ("comelec", "commission on elections"),
    "dswd.gov.ph": ("dswd", "department of social welfare"),
    "doh.gov.ph": ("doh", "department of health"),
    "dpwh.gov.ph": ("dpwh", "department of public works"),
    "deped.gov.ph": ("deped", "department of education"),
    "dilg.gov.ph": ("dilg", "department of the interior"),
    "bsp.gov.ph": ("bsp", "bangko sentral"),
    "bacoor.gov.ph": ("bacoor",),
    "quezoncity.gov.ph": ("quezon city",),
    "cebu.gov.ph": ("cebu",),
    "davaocity.gov.ph": ("davao",),
    "iloilocity.gov.ph": ("iloilo",),
    "manila.gov.ph": ("manila",),
    "makati.gov.ph": ("makati",),
    "pasigcity.gov.ph": ("pasig",),
}

_MERGE_LOCK = threading.Lock()
_INDEPENDENCE_MERGE_LOG: list[dict[str, str]] = []


def _record_merge(reason: str, detail: str = "") -> None:
    with _MERGE_LOCK:
        _INDEPENDENCE_MERGE_LOG.append({"reason": reason, "detail": detail[:64]})


def get_independence_merge_log() -> list[dict[str, str]]:
    """Return independence merge log (reasons/group labels only; never article or claim text)."""
    with _MERGE_LOCK:
        return list(_INDEPENDENCE_MERGE_LOG)


def reset_independence_merge_log() -> None:
    """Clear independence merge log (for tests)."""
    with _MERGE_LOCK:
        _INDEPENDENCE_MERGE_LOG.clear()


def _norm(text: str) -> str:
    folded = unicodedata.normalize("NFKD", str(text or ""))
    ascii_text = "".join(ch for ch in folded if not unicodedata.combining(ch))
    clean = re.sub(r"[^\w\s]", " ", ascii_text.casefold())
    return " ".join(clean.split())


def _host_from_url(url: str) -> str:
    host = (urlparse(str(url or "")).hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    return host


def _domain_matches(host: str, domain: str) -> bool:
    d = domain.lower().lstrip(".")
    return bool(host and (host == d or host.endswith(f".{d}")))


def publisher_group_for_url(url: str) -> str:
    """Return configured publisher group name or normalized hostname for independence grouping."""
    host = _host_from_url(url)
    if not host:
        return ""
    groups = settings.PUBLISHER_GROUPS or {}
    for key, val in sorted(groups.items(), key=lambda kv: len(kv[0]), reverse=True):
        if isinstance(val, list):
            if any(_domain_matches(host, d) for d in val):
                return f"group:{key}"
        elif _domain_matches(host, key):
            return f"group:{val}"
    return host


def _tokens(text: str) -> list[str]:
    return [tok for tok in _norm(text).split() if len(tok) > 1]


def _strip_claim_text(text: str, claim_text: str) -> list[str]:
    norm_text = _norm(text)
    norm_claim = _norm(claim_text)
    if norm_claim and len(norm_claim.split()) >= 4:
        norm_text = norm_text.replace(norm_claim, " ")
    toks = [tok for tok in norm_text.split() if len(tok) > 1]
    if not norm_claim:
        return toks
    claim_tok_set = set(norm_claim.split())
    return [t for t in toks if t not in claim_tok_set]


_QUOTED_RE = re.compile(r"[\"“”][^\"“”]{12,}[\"“”]")


def _strip_quoted(text: str) -> str:
    return _QUOTED_RE.sub(" ", text)


def _jaccard(tokens_a: list[str], tokens_b: list[str]) -> float:
    sa, sb = set(tokens_a), set(tokens_b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _has_shared_ngram(tokens_a: list[str], tokens_b: list[str], n: int = 8) -> bool:
    if len(tokens_a) < n or len(tokens_b) < n:
        return False
    ngrams_a = {tuple(tokens_a[i : i + n]) for i in range(len(tokens_a) - n + 1)}
    for j in range(len(tokens_b) - n + 1):
        if tuple(tokens_b[j : j + n]) in ngrams_a:
            return True
    return False


def _wire_tags(item: dict) -> set[str]:
    text = f"{item.get('title', '')} {item.get('snippet', '')}"
    tags: set[str] = set()
    for idx, pat in enumerate(_WIRE_PATTERNS):
        if pat.search(text):
            tags.add(f"wire:{idx}")
    return tags


def is_tsek_coalition_pair(item_a: dict, item_b: dict, claim_text: str = "") -> bool:
    """Detect shared coalition fact-check between tsek.ph hub and partner domains."""
    cfg = settings.TSEK_COALITION or {}
    hub = str(cfg.get("hub_domain") or "tsek.ph").lower()
    partners = [str(d).lower() for d in (cfg.get("partner_domains") or [])]
    if not partners:
        return False

    host_a = _host_from_url(item_a.get("source_url", ""))
    host_b = _host_from_url(item_b.get("source_url", ""))
    a_hub, b_hub = _domain_matches(host_a, hub), _domain_matches(host_b, hub)
    a_part = any(_domain_matches(host_a, p) for p in partners)
    b_part = any(_domain_matches(host_b, p) for p in partners)
    if not ((a_hub and b_part) or (b_hub and a_part)):
        return False

    text_a = f"{item_a.get('title', '')} {item_a.get('snippet', '')}"
    text_b = f"{item_b.get('title', '')} {item_b.get('snippet', '')}"
    combined_lower = f"{text_a} {text_b}".lower()
    if "tsek.ph" in combined_lower or "via tsek" in combined_lower:
        return True
    ta = _strip_claim_text(item_a.get("title", ""), claim_text)
    tb = _strip_claim_text(item_b.get("title", ""), claim_text)
    if ta and tb and _jaccard(ta, tb) >= 0.45:
        return True
    return _has_shared_ngram(_strip_claim_text(text_a, claim_text), _strip_claim_text(text_b, claim_text), n=6)


def are_sources_dependent(item_a: dict, item_b: dict, claim_text: str = "") -> tuple[bool, str, str]:
    """Check if two articles originate from the same group/wire/syndicated copy (excluding claim text)."""
    url_a = str(item_a.get("source_url") or "")
    url_b = str(item_b.get("source_url") or "")
    if url_a and url_b:
        grp_a = publisher_group_for_url(url_a)
        grp_b = publisher_group_for_url(url_b)
        if grp_a and grp_a == grp_b:
            return True, "publisher_group", grp_a
    elif item_a.get("publisher") and item_a.get("publisher") == item_b.get("publisher"):
        return True, "publisher_name", str(item_a.get("publisher", ""))[:32]

    if is_tsek_coalition_pair(item_a, item_b, claim_text=claim_text):
        return True, "tsek_coalition", "tsek_coalition"

    tags_a = _wire_tags(item_a)
    tags_b = _wire_tags(item_b)
    if tags_a & tags_b:
        return True, "wire_tag", ",".join(sorted(tags_a & tags_b))

    title_a = _strip_claim_text(str(item_a.get("title") or ""), claim_text)
    title_b = _strip_claim_text(str(item_b.get("title") or ""), claim_text)
    if len(title_a) >= 2 and len(title_b) >= 2 and _jaccard(title_a, title_b) >= 0.65:
        return True, "title_jaccard", "title_overlap"

    # Shared quotations of the same statement are not evidence of copying; compare the outlets' own prose.
    snip_a = _strip_claim_text(_strip_quoted(str(item_a.get("snippet") or "")), claim_text)
    snip_b = _strip_claim_text(_strip_quoted(str(item_b.get("snippet") or "")), claim_text)
    if len(snip_a) >= 4 and len(snip_b) >= 4 and _jaccard(snip_a, snip_b) >= 0.60:
        return True, "snippet_jaccard", "snippet_overlap"

    # Independent outlets routinely quote the same official statement word for word; only shared
    # *unquoted* prose suggests copied text, so quoted passages are removed before the n-gram check.
    body_a = title_a + snip_a
    body_b = title_b + snip_b
    if _has_shared_ngram(body_a, body_b, n=8):
        return True, "shared_ngram", "8gram"
    return False, "", ""


def count_independent_sources(items: list[dict], claim_text: str = "") -> int:
    """Count connected components of independent sources among items and log merge reasons."""
    n = len(items)
    if n == 0:
        return 0
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            dep, reason, detail = are_sources_dependent(items[i], items[j], claim_text=claim_text)
            if dep:
                _record_merge(reason, detail)
                union(i, j)

    return len({find(i) for i in range(n)})


def _parse_pub_date(raw: Any) -> date | None:
    text = str(raw or "").strip()
    if not text:
        return None
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", text)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    for fmt in ("%Y-%m-%d", "%B %d, %Y", "%b %d, %Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(text[:30], fmt).date()
        except ValueError:
            continue
    return None


def _item_tier(item: dict) -> str:
    host = _host_from_url(item.get("source_url", ""))
    tier_map = settings.DOMAIN_TIER_MAP or {}
    if host and tier_map:
        for domain, tier_name in sorted(tier_map.items(), key=lambda kv: len(kv[0]), reverse=True):
            if _domain_matches(host, domain):
                return tier_name
    tier = item.get("source_tier")
    if tier:
        return str(tier)
    return "other"


def is_claim_time_sensitive(claim_text: str, understanding: ClaimUnderstanding | None = None) -> bool:
    """Return True if claim involves time-sensitive status, statistics, prices, laws, or ongoing programs."""
    if understanding:
        if understanding.claim_type in {ClaimType.PERSON_STATUS, ClaimType.STATISTIC}:
            return True
        if understanding.resolved_date or (understanding.slots.when or "").strip():
            return True
        if _EXPLICIT_TIME_MARKER_RE.search(claim_text or ""):
            return True
    elif _EXPLICIT_TIME_MARKER_RE.search(claim_text or ""):
        return True
    if _TIME_SENSITIVE_MARKER_RE.search(claim_text or ""):
        return True
    return False


def check_debunk_exemption(
    item: dict,
    understanding: ClaimUnderstanding | None,
    claim_text: str = "",
    stance: str = "contradicting",
    as_of_date: date | None = None,
) -> tuple[bool, str | None]:
    """Check whether a dated fact-checker / archive debunk qualifies for the staleness exemption."""
    if stance != "contradicting":
        return False, None
    tier = _item_tier(item)
    if tier != "fact_checker" and item.get("source_type") != "local_archive":
        return False, None
    today = as_of_date or date.today()
    pub_date = _parse_pub_date(item.get("published_date"))
    if pub_date is None:
        return False, None

    policy = settings.VERDICT_POLICY or {}
    max_age = int(policy.get("debunk_exemption_max_days", 1825))
    age_days = (today - pub_date).days
    if age_days > max_age:
        return False, None

    ctype = (
        understanding.claim_type.value
        if understanding and hasattr(understanding.claim_type, "value")
        else str(understanding.claim_type if understanding else "event")
    )
    if ctype not in {"event", "policy", "quote"}:
        return False, None
    if is_claim_time_sensitive(claim_text, understanding):
        return False, None

    # Require full subject name in debunk text when claim names a multi-word subject/person
    subj = (understanding.subject if understanding else "") or ""
    if subj and not _mentions_full_name(item, str(item.get("snippet") or ""), subj):
        return False, None

    return True, f"rated false by {item.get('publisher') or 'fact-checker'} on {pub_date.isoformat()}"


def is_article_stale(
    item: dict,
    understanding: ClaimUnderstanding | None,
    as_of_date: date | None = None,
    claim_text: str = "",
    stance: str = "contextual",
) -> tuple[bool, str | None]:
    """Check article published_date freshness against the 3 F.1 cases + debunk exemption."""
    today = as_of_date or date.today()
    pub_date = _parse_pub_date(item.get("published_date"))
    if pub_date is None:
        return False, "missing_published_date"

    if understanding is None:
        return False, None

    policy = settings.VERDICT_POLICY or {}
    policy_map = policy.get("staleness_days_by_claim_type", {})
    ctype = understanding.claim_type.value if hasattr(understanding.claim_type, "value") else str(understanding.claim_type)
    age_days = (today - pub_date).days

    # Derive tense strictly in code (ignore LLM's is_present_tense flag).
    code_present = compute_is_present_tense(
        claim_text or understanding.slots.what,
        understanding.claim_type,
        resolved_date=understanding.resolved_date,
        date_precision=understanding.date_precision,
        when_raw=understanding.slots.when,
    )

    kind = getattr(understanding, "claim_kind", "event")
    if kind == "scheduled_announcement" and understanding.resolved_date and re.fullmatch(r"\d{4}-\d{2}-\d{2}", understanding.resolved_date):
        # An announcement for a date: published a few days before it up to the day after, not weeks away from it.
        target = date.fromisoformat(understanding.resolved_date)
        lead = int(policy.get("scheduled_announcement_max_lead_days", 7))
        offset = (pub_date - target).days
        if offset < -lead:
            return True, f"stale_scheduled_early_{-offset}d"
        if offset > 1:
            return True, f"stale_scheduled_after_{offset}d"
        return False, None
    if kind == "ongoing_state" and not (understanding.resolved_date and not (understanding.date_precision == "relative" and code_present)):
        # Something said to be true right now (is detained, still closed): recent reports of it stay valid for 30 days.
        max_days = int(policy_map.get("ongoing_state", 30))
        if age_days > max_days:
            return True, f"stale_ongoing_state_{age_days}d"
        return False, None

    # Case 1: Claims with a resolved date (other than relative 'today'/'ngayon') are checked against the claim date, not today.
    is_relative_today = understanding.date_precision == "relative" and code_present
    if understanding.resolved_date and not is_relative_today:
        return False, None

    # Debunk exemption (contradiction only, enduring non-time-sensitive claims)
    exempt, exempt_note = check_debunk_exemption(
        item,
        understanding,
        claim_text=claim_text or understanding.slots.what,
        stance=stance,
        as_of_date=today,
    )
    if exempt:
        return False, exempt_note

    # Case 2: Explicit present-tense claims & person_status -> 7 days default for activity/event
    if ctype == "person_status":
        max_days = int(policy_map.get("person_status", 7))
        if age_days > max_days:
            return True, f"stale_person_status_{age_days}d"
        return False, None

    if code_present:
        if ctype == "event":
            max_days = int(policy_map.get("present_event", 7))
        else:
            max_days = int(policy_map.get(ctype, 365))
        if age_days > max_days:
            return True, f"stale_present_{ctype}_{age_days}d"
        return False, None

    # Case 3: Undated claims -> undated event 60 days, policy/statistic/quote unchanged
    if ctype in policy_map:
        max_days = int(policy_map[ctype])
        if age_days > max_days:
            return True, f"stale_undated_{ctype}_{age_days}d"

    return False, None


def quote_contains_claim_anchor(
    quote: str,
    understanding: ClaimUnderstanding | None,
    claim_text: str = "",
    item: dict | None = None,
    high_stakes: bool = False,
    extra_anchor_text: str = "",
) -> bool:
    """Verify a supporting quote mentions the claim's resolved place or date anchor when specified.

    For ordinary claims the anchor may also appear in the cited article's title or lead (first 600
    characters); high-stakes claims require it inside the quote itself.
    """
    if understanding is None:
        return True
    anchor_text = quote
    if item is not None and not high_stakes:
        # The quote must itself be about the claim (share a content word) before borrowing anchors
        # from the same article's title/lead; an unrelated quote never inherits them.
        claim_content = {
            t for t in _norm(claim_text or understanding.slots.what).split()
            if len(t) >= 4 and t not in _PLACE_STOPWORDS and t not in _NAME_STOPWORDS
        }
        if claim_content & set(_norm(quote).split()):
            anchor_text = f"{quote} {item.get('title', '')} {str(item.get('snippet') or '')[:600]}"
    if extra_anchor_text:  # validated verbatim spans from the same article (place/time confirmations)
        anchor_text = f"{anchor_text} {extra_anchor_text}"
    qnorm = _norm(anchor_text)
    if not qnorm:
        return False

    where = (understanding.slots.where or "").strip()
    if where:
        resolved = resolve_place(where)
        candidates: set[str] = set()
        if resolved.get("status") == "resolved":
            for key in ("name", "bare_name"):
                val = _norm(resolved.get(key, ""))
                if val:
                    candidates.add(val)
            for tok in _norm(resolved.get("bare_name", "")).split():
                if len(tok) >= 4 and tok not in _PLACE_STOPWORDS:
                    candidates.add(tok)
        else:
            candidates.add(_norm(where))
            for tok in _norm(where).split():
                if len(tok) >= 3 and tok not in _PLACE_STOPWORDS:
                    candidates.add(tok)
        for alias in ("qc", "gensan", "cdo", "ncr", "metro manila"):
            if alias in _norm(where) or alias in _norm(claim_text):
                candidates.add(alias)
        if not any(re.search(rf"\b{re.escape(c)}\b", qnorm) for c in candidates if c):
            return False

    resolved_date = (understanding.resolved_date or "").strip()
    when = (understanding.slots.when or "").strip()
    is_present_adverb = (
        getattr(understanding, "date_precision", "none") == "relative"
        and compute_is_present_tense(
            claim_text or understanding.slots.what,
            understanding.claim_type,
            resolved_date=resolved_date,
            date_precision=understanding.date_precision,
            when_raw=when,
        )
    )
    if (resolved_date or when) and not is_present_adverb:
        date_matched = False
        if resolved_date and re.fullmatch(r"\d{4}-\d{2}-\d{2}", resolved_date):
            yr, mo, dy = int(resolved_date[:4]), int(resolved_date[5:7]), int(resolved_date[8:10])
            months = _MONTH_NAMES.get(mo, ())
            has_month = any(re.search(rf"\b{m}\b", qnorm) for m in months)
            has_day = bool(re.search(rf"\b0?{dy}\b", qnorm))
            has_iso = resolved_date in str(anchor_text)
            has_numeric = bool(re.search(rf"\b0?{mo}\s*[/\-]\s*0?{dy}(?:\s*[/\-]\s*(?:{yr}|{yr % 100:02d}))?\b", str(anchor_text)))
            date_matched = has_iso or has_numeric or (has_month and has_day)
        elif resolved_date and re.fullmatch(r"\d{4}-\d{2}", resolved_date):
            yr, mo = int(resolved_date[:4]), int(resolved_date[5:7])
            months = _MONTH_NAMES.get(mo, ())
            has_month = any(re.search(rf"\b{m}\b", qnorm) for m in months)
            date_matched = resolved_date in str(anchor_text) or (has_month and str(yr) in qnorm)
        elif resolved_date and re.fullmatch(r"\d{4}", resolved_date):
            date_matched = resolved_date in qnorm

        if not date_matched and when:
            wnorm = _norm(when)
            if wnorm and wnorm in qnorm:
                date_matched = True

        if not date_matched:
            return False

    return True


def is_high_stakes_claim(understanding: ClaimUnderstanding | None, claim_text: str = "") -> bool:
    """Return True if the claim touches a high-stakes domain or event predicate."""
    if understanding and getattr(understanding, "is_high_stakes", False):
        return True
    policy = (settings.VERDICT_POLICY or {}).get("high_stakes", {})
    prefixes = tuple(str(p).lower() for p in (policy.get("event_prefixes") or ()))
    keywords = [str(k).lower() for k in (policy.get("keywords") or [])]

    ev_type, _ = classify_event_type(
        claim_text or (f"{understanding.predicate} {understanding.slots.what}" if understanding else "")
    )
    if prefixes and any(ev_type.lower().startswith(p) for p in prefixes):
        return True

    haystack = _norm(f"{claim_text} {understanding.predicate if understanding else ''} {understanding.slots.what if understanding else ''}")
    for kw in keywords:
        kwnorm = _norm(kw)
        if kwnorm and re.search(rf"\b{re.escape(kwnorm)}\b", haystack):
            return True
    return False


def _assumed_full_name(understanding: ClaimUnderstanding | None) -> str | None:
    if not understanding:
        return None
    for a in understanding.assumptions:
        if a.field == "subject" and a.ambiguous:
            candidate = a.resolved.split("(")[0].strip()
            if candidate:
                return candidate
    return None


def _mentions_full_name(item: dict, quote: str, full_name: str) -> bool:
    text = _norm(f"{item.get('title', '')} {item.get('snippet', '')} {quote}")
    tokens = [t for t in _norm(full_name).split() if t and t not in _NAME_STOPWORDS and t not in {"jr", "sr", "ii", "iii"}]
    if len(tokens) < 2:
        return all(re.search(rf"\b{re.escape(t)}\b", text) for t in tokens)
    first_tok, last_tok = tokens[0], tokens[-1]
    return bool(re.search(rf"\b{re.escape(first_tok)}\b", text) and re.search(rf"\b{re.escape(last_tok)}\b", text))


def _is_coi_official_source(item: dict, claim_text: str, understanding: ClaimUnderstanding | None) -> bool:
    """Detect conflict-of-interest: official source alone judging same office's own conduct or performance."""
    if _item_tier(item) != "official_lgu":
        return False
    combined = f"{claim_text} {understanding.subject if understanding else ''} {understanding.slots.what if understanding else ''}"
    if not _COI_CONDUCT_RE.search(combined):
        return False
    host = _host_from_url(item.get("source_url", ""))
    norm_claim = _norm(combined)
    aliases = _AGENCY_DOMAIN_ALIASES.get(host)
    if aliases:
        return any(re.search(rf"\b{re.escape(_norm(a))}\b", norm_claim) for a in aliases)
    # Generic .gov.ph prefix check (e.g. agency.gov.ph)
    stem = host.split(".")[0] if host else ""
    return bool(len(stem) >= 3 and re.search(rf"\b{re.escape(stem)}\b", norm_claim))


def _dated_by_article_text(comp: dict, today: date) -> bool:
    """True when an undated article's own text places the event within the last 30 / next 60 days."""
    if comp.get("date_source") != "article_text":
        return False
    event = _parse_pub_date(comp.get("article_event_date"))
    return bool(event and -30 <= (event - today).days <= 60)


def _has_top_tier(items: list[dict]) -> bool:
    return any(_item_tier(item) in {"official_lgu", "fact_checker"} for item in items)


def _has_non_coi_top_tier(items: list[dict], claim_text: str, understanding: ClaimUnderstanding | None) -> bool:
    return any(
        _item_tier(item) in {"official_lgu", "fact_checker"}
        and not _is_coi_official_source(item, claim_text, understanding)
        for item in items
    )


def _has_non_coi_official_tier(items: list[dict], claim_text: str, understanding: ClaimUnderstanding | None) -> bool:
    return any(
        _item_tier(item) == "official_lgu"
        and not _is_coi_official_source(item, claim_text, understanding)
        for item in items
    )


_WEAK_REASON_FOR_ASPECT = {
    "event": ("event_type", "unknown", "match", ("event_unknown",)),
    "subject": ("subject", "unknown", "match", ("subject_unknown",)),
    "place": ("place", "unknown", "match", ("place_unknown",)),
    "time": ("date", "unknown", "match", ("date_unknown",)),
}


def _apply_claim_match(comp: dict, claim_match: dict) -> dict:
    """Upgrade *unknown* slots the evaluator confirmed (with a validated span). Mismatches/conflicts stay."""
    if not claim_match:
        return comp
    updated = dict(comp)
    weak = list(updated.get("weak_reasons") or [])
    blocking = list(updated.get("blocking_reasons", weak) or [])
    changed = False
    for aspect, (slot, from_status, to_status, reasons) in _WEAK_REASON_FOR_ASPECT.items():
        if claim_match.get(aspect) == "yes" and updated.get(slot) == from_status:
            updated[slot] = to_status
            weak = [r for r in weak if r not in reasons]
            blocking = [r for r in blocking if r not in reasons]
            changed = True
    if changed:
        updated["weak_reasons"], updated["blocking_reasons"] = weak, blocking
        updated["weak_evidence"] = bool(blocking)
        updated["model_confirmed"] = True
    return updated


def apply_verdict_rule_table(
    claim_text: str,
    understanding: ClaimUnderstanding | None,
    evidence: list[dict],
    citations: list[dict],
    slot_comparisons: dict[str, dict] | None = None,
    discarded: list[dict] | None = None,
    as_of_date: date | None = None,
    claim_matches: dict[str, dict] | None = None,
) -> dict:
    """Compute final authoritative verdict strictly from docs/verdict-rules.md.

    claim_matches: per-article "same subject/event/place/time" confirmations from the evaluator, each backed by a
    verbatim span that was validated against the article. They can turn an *unknown* slot into a match (the
    word-overlap checks cannot read Taglish or paraphrases) but never override a mismatch or conflict.
    """
    today = as_of_date or date.today()
    by_id = {item["id"]: item for item in evidence if item.get("id")}
    comps = slot_comparisons or {}
    rule_reasons: list[str] = []

    if discarded and not evidence:
        rule_reasons.append("all_articles_discarded")
        return {
            "verdict": "insufficient_evidence",
            "independent_support_count": 0,
            "independent_contradict_count": 0,
            "qualifying_support_ids": [],
            "qualifying_contradict_ids": [],
            "rule_reasons": rule_reasons,
            "high_stakes": is_high_stakes_claim(understanding, claim_text),
            "max_published_date": None,
            "debunk_notes": [],
            "closest_matches": [],
            "would_support_if_single_source": False,
        }

    high_stakes = is_high_stakes_claim(understanding, claim_text)
    subject_ambiguous = bool(
        understanding
        and understanding.claim_type == ClaimType.PERSON_STATUS
        and any(a.field == "subject" and a.ambiguous for a in understanding.assumptions)
    )
    assumed_name = _assumed_full_name(understanding)

    qualifying_support: list[dict] = []
    qualifying_contradict: list[dict] = []
    debunk_notes: list[str] = []
    coi_hits = False
    item_why_not: dict[str, list[str]] = {}
    matched_support_anchors: dict[str, list[str]] = {}

    def _add_why(eid_key: str, code: str) -> None:
        lst = item_why_not.setdefault(eid_key, [])
        if code not in lst:
            lst.append(code)

    for cit in citations:
        eid = cit.get("evidence_id")
        item = by_id.get(eid)
        if not item:
            continue
        rel = cit.get("relevance")
        quote = str(cit.get("quote") or "")
        comp = comps.get(eid) or item.get("slot_comparison") or {}
        cm = (claim_matches or {}).get(eid) or {}
        comp = _apply_claim_match(comp, cm)
        confirmed_event = cm.get("event") == "yes"
        span_anchor_text = " ".join(str(v) for v in (cm.get("spans") or {}).values() if v)
        mismatch = comp.get("mismatch_slots") or []

        anchors_hit: list[str] = []
        if comp.get("place") == "match":
            anchors_hit.append("where")
        if comp.get("date") == "match":
            anchors_hit.append("when")
        if comp.get("event_type") == "match":
            anchors_hit.append("what")
        if comp.get("subject") == "match":
            anchors_hit.append("subject")
        for extra_a in (comp.get("matched_anchors") or []):
            if extra_a not in anchors_hit:
                anchors_hit.append(extra_a)
        matched_support_anchors[eid] = anchors_hit

        if mismatch:
            rule_reasons.append(f"{eid}:slot_mismatch:{','.join(mismatch)}")
            _add_why(eid, f"mismatch_{'_'.join(mismatch)}")
            continue

        stale, stale_reason = is_article_stale(
            item,
            understanding,
            as_of_date=today,
            claim_text=claim_text,
            stance=str(rel),
        )
        if stale:
            rule_reasons.append(f"{eid}:{stale_reason}")
            _add_why(eid, "stale")
            continue

        if rel == "supporting":
            blocked = False
            if comp.get("event_type") == "conflict":
                rule_reasons.append(f"{eid}:conflicting_detail:{comp.get('conflict_reason', 'conflict')}")
                _add_why(eid, "conflicting_detail")
                blocked = True
            blocking_reasons = (
                list(comp.get("weak_reasons") or [])
                if high_stakes
                else list(comp.get("blocking_reasons", comp.get("weak_reasons")) or [])
            )
            if blocking_reasons:
                reasons = blocking_reasons
                rule_reasons.append(f"{eid}:weak_support:{','.join(reasons)}")
                for r in reasons:
                    if "place" in r:
                        _add_why(eid, "weak_place")
                    elif "date" in r or "announced" in r:
                        _add_why(eid, "weak_date")
                    elif "event" in r:
                        _add_why(eid, "weak_event")
                    elif "subject" in r:
                        _add_why(eid, "weak_subject")
                blocked = True
            if stale_reason == "missing_published_date":
                if _dated_by_article_text(comp, today):
                    # No publication date from search, but the article text dates the event to now.
                    rule_reasons.append(f"{eid}:dated_by_article_text")
                else:
                    rule_reasons.append(f"{eid}:missing_published_date")
                    _add_why(eid, "missing_date")
                    blocked = True
            if subject_ambiguous:
                rule_reasons.append(f"{eid}:ambiguous_subject_support_weak")
                _add_why(eid, "weak_subject")
                blocked = True
            if not quote_contains_claim_anchor(
                quote, understanding, claim_text=claim_text, item=item, high_stakes=high_stakes,
                extra_anchor_text=span_anchor_text,
            ):
                rule_reasons.append(f"{eid}:quote_missing_claim_anchor")
                _add_why(eid, "quote_missing_anchor")
                blocked = True
            if not blocked and understanding and understanding.claim_type != ClaimType.PERSON_STATUS and not confirmed_event:
                claim_evt, _ = classify_event_type(claim_text or f"{understanding.predicate} {understanding.slots.what}")
                if claim_evt == "unknown":
                    od_q = check_open_domain_anchors(
                        claim_text or understanding.slots.what,
                        understanding,
                        {**item, "snippet": f"{quote} {item.get('snippet', '')}".strip()},
                    )
                    if od_q.get("what") != "match" or od_q.get("subject") == "mismatch":
                        rule_reasons.append(f"{eid}:open_domain_anchor_missing_in_quote_or_snippet")
                        _add_why(eid, "quote_missing_anchor")
                        blocked = True
            if blocked:
                continue
            if _is_coi_official_source(item, claim_text, understanding):
                coi_hits = True
                rule_reasons.append(f"{eid}:conflict_of_interest")
                _add_why(eid, "conflict_of_interest")
            qualifying_support.append(item)

        elif rel == "contradicting":
            if understanding and understanding.claim_type != ClaimType.PERSON_STATUS and comp.get("event_type") != "conflict":
                claim_evt_c, _ = classify_event_type(claim_text or f"{understanding.predicate} {understanding.slots.what}")
                if claim_evt_c == "unknown":
                    od_c = check_open_domain_anchors(
                        claim_text or understanding.slots.what,
                        understanding,
                        {**item, "snippet": f"{quote} {item.get('snippet', '')}".strip()},
                    )
                    if od_c.get("what") not in {"match", "conflict"} and not od_c.get("matched_anchors"):
                        rule_reasons.append(f"{eid}:contradiction_not_about_claim")
                        _add_why(eid, "quote_missing_anchor")
                        continue
            if comp.get("event_type") == "conflict":
                rule_reasons.append(f"{eid}:conflict_contradiction:{comp.get('conflict_reason', 'conflict')}")
            if stale_reason == "missing_published_date":
                rule_reasons.append(f"{eid}:missing_published_date")
                _add_why(eid, "missing_date")
                continue
            if comp.get("date_kind_match") == "announced_vs_happened":
                rule_reasons.append(f"{eid}:announced_vs_happened")
                _add_why(eid, "weak_date")
                continue
            if subject_ambiguous and assumed_name:
                if not _mentions_full_name(item, quote, assumed_name):
                    rule_reasons.append(f"{eid}:missing_assumed_full_name")
                    _add_why(eid, "weak_subject")
                    continue
            if stale_reason and stale_reason.startswith("rated false by "):
                debunk_notes.append(stale_reason)
            if _is_coi_official_source(item, claim_text, understanding):
                coi_hits = True
                rule_reasons.append(f"{eid}:conflict_of_interest")
                _add_why(eid, "conflict_of_interest")
            qualifying_contradict.append(item)

    ind_sup = count_independent_sources(qualifying_support, claim_text=claim_text)
    ind_con = count_independent_sources(qualifying_contradict, claim_text=claim_text)
    sup_top = _has_non_coi_top_tier(qualifying_support, claim_text, understanding)
    sup_official = _has_non_coi_official_tier(qualifying_support, claim_text, understanding)
    con_top = _has_non_coi_top_tier(qualifying_contradict, claim_text, understanding)

    # Support threshold (state_media is standard tier, never satisfies high-stakes official requirement; COI restricted)
    if subject_ambiguous:
        support_passes = False
    elif high_stakes:
        support_passes = bool(qualifying_support) and (sup_official or ind_sup >= 2)
    else:
        support_passes = bool(qualifying_support) and (sup_top or ind_sup >= 2)

    if qualifying_support and not support_passes:
        if coi_hits:
            rule_reasons.append("conflict_of_interest_requires_external_corroboration")
        elif high_stakes and not sup_official and ind_sup < 2:
            rule_reasons.append("high_stakes_support_requires_official_or_2_independent")
            for q_it in qualifying_support:
                if _item_tier(q_it) == "state_media":
                    _add_why(q_it["id"], "state_media_only")
                else:
                    _add_why(q_it["id"], "single_independent_source")
        elif not sup_top and ind_sup < 2:
            rule_reasons.append("single_non_top_tier_support")
            for q_it in qualifying_support:
                if _item_tier(q_it) == "state_media":
                    _add_why(q_it["id"], "state_media_only")
                else:
                    _add_why(q_it["id"], "single_independent_source")

    # Contradiction threshold
    if subject_ambiguous:
        has_direct_fact_check = any(
            _item_tier(item) == "fact_checker" for item in qualifying_contradict
        )
        contradict_passes = (ind_con >= 2) or has_direct_fact_check
        if qualifying_contradict and not contradict_passes:
            rule_reasons.append("surname_only_requires_2_independent_recent_sources")
    else:
        contradict_passes = bool(qualifying_contradict) and (con_top or ind_con >= 2)
        if qualifying_contradict and not contradict_passes and coi_hits:
            rule_reasons.append("conflict_of_interest_requires_external_corroboration")

    # Precedence (F.1): top-tier beats lower-tier only when lower side has <= 1 independent source; otherwise mixed
    if support_passes and contradict_passes:
        if con_top and not sup_top:
            if ind_sup <= 1:
                verdict = "contradicted"
                rule_reasons.append("top_tier_contradict_beats_lower_tier_support")
            else:
                verdict = "mixed"
                rule_reasons.append("mixed_top_tier_vs_multi_independent_lower")
        elif sup_top and not con_top:
            if ind_con <= 1:
                verdict = "supported"
                rule_reasons.append("top_tier_support_beats_lower_tier_contradict")
            else:
                verdict = "mixed"
                rule_reasons.append("mixed_top_tier_vs_multi_independent_lower")
        else:
            verdict = "mixed"
            rule_reasons.append("peer_conflicting_evidence")
    elif contradict_passes:
        verdict = "contradicted"
    elif support_passes:
        verdict = "supported"
    else:
        verdict = "insufficient_evidence"

    # A single trusted national outlet that clearly matches the claim is "reported": real news is not
    # "insufficient" just because only one outlet has published it so far. Contradictions, ambiguity and
    # conflicts of interest still prevent it.
    reported_single = (
        verdict == "insufficient_evidence"
        and not subject_ambiguous
        and not coi_hits
        and not qualifying_contradict
        and ind_sup == 1
        and bool(qualifying_support)
        and any(_item_tier(it) == "national_news" for it in qualifying_support)
    )
    if reported_single:
        verdict = "reported"
        rule_reasons.append("single_trusted_outlet_reported")

    # Priority 6: Track how often single-source national_news fails only due to the 2-source requirement
    would_support_single = (
        verdict in {"insufficient_evidence", "reported"}
        and not high_stakes
        and not qualifying_contradict
        and ind_sup == 1
        and len(qualifying_support) == 1
        and _item_tier(qualifying_support[0]) == "national_news"
        and not coi_hits
    )
    if would_support_single:
        record_validation_rejection("would_support_if_single_source")

    # Priority 5: Closest matches transparency list (top 3 non-mismatched items)
    closest_matches: list[dict] = []
    if verdict in {"insufficient_evidence", "reported"}:
        scored_candidates = []
        for item in evidence:
            eid = item.get("id", "")
            comp = comps.get(eid) or item.get("slot_comparison") or {}
            if comp.get("mismatch_slots"):
                continue
            anchors = matched_support_anchors.get(eid)
            if anchors is None:
                anchors = []
                if comp.get("place") == "match":
                    anchors.append("where")
                if comp.get("date") == "match":
                    anchors.append("when")
                if comp.get("event_type") == "match":
                    anchors.append("what")
                if comp.get("subject") == "match":
                    anchors.append("subject")
                anchors.extend(comp.get("matched_anchors") or [])
                anchors = list(dict.fromkeys(anchors))
            reasons = list(item_why_not.get(eid) or [])
            if not reasons and not item.get("published_date"):
                reasons.append("missing_date")
            if not reasons and comp.get("weak_evidence"):
                for r in (comp.get("weak_reasons") or []):
                    if "place" in r and "weak_place" not in reasons:
                        reasons.append("weak_place")
                    elif "event" in r and "weak_event" not in reasons:
                        reasons.append("weak_event")
            if item.get("relevance") == "supporting" or anchors:
                score_rank = (1 if item.get("relevance") == "supporting" else 0, len(anchors), 1 if item.get("published_date") else 0)
                scored_candidates.append((score_rank, item, anchors, reasons))
        scored_candidates.sort(key=lambda t: t[0], reverse=True)
        for _, item, anchors, reasons in scored_candidates[:3]:
            closest_matches.append({
                "publisher": str(item.get("publisher") or "")[:120],
                "published_date": item.get("published_date"),
                "source_tier": _item_tier(item),
                "source_url": str(item.get("source_url") or ""),
                "title": str(item.get("title") or "")[:300],
                "matched_anchors": anchors[:8],
                "why_not_qualifying": reasons[:6],
            })

    reported_single_info = None
    if verdict == "reported":
        src = next((it for it in qualifying_support if _item_tier(it) == "national_news"), qualifying_support[0])
        reported_single_info = {
            "publisher": str(src.get("publisher") or "")[:120],
            "published_date": src.get("published_date"),
        }

    dated_pool = (
        qualifying_support + qualifying_contradict
        if (qualifying_support or qualifying_contradict)
        else []
    )
    pub_dates = [d for d in (_parse_pub_date(it.get("published_date")) for it in dated_pool) if d is not None]
    max_pub = max(pub_dates).isoformat() if pub_dates else None

    return {
        "verdict": verdict,
        "independent_support_count": ind_sup,
        "independent_contradict_count": ind_con,
        "qualifying_support_ids": [item["id"] for item in qualifying_support],
        "qualifying_contradict_ids": [item["id"] for item in qualifying_contradict],
        "rule_reasons": rule_reasons,
        "high_stakes": high_stakes,
        "max_published_date": max_pub,
        "debunk_notes": list(dict.fromkeys(debunk_notes)),
        "closest_matches": closest_matches,
        "would_support_if_single_source": would_support_single,
        "reported_source": reported_single_info,
    }
