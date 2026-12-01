"""Concurrent archive and live-search retrieval with tiered sources, dedup, and /extract fallback."""
from __future__ import annotations

import asyncio
from datetime import date, timedelta
import hashlib
import json
import logging
import re
import time
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse
import httpx
from config import settings
from db.database import Archive, load_records
from services.budget import ExtractBudget, record_live_pubdate
from services.claim_understanding import (
    ClaimType,
    ClaimUnderstanding,
    MAX_QUERY_CHARS,
    build_anchor_query,
    resolve_temporal_expression,
    sanitize_query,
)
from services.embeddings import cosine_similarity, embed_text, embed_texts, model_signature
from services.entities import is_title, resolve_people
from services.slot_comparison import _text_mentions_date

logger = logging.getLogger("unfake")

_PUB_DATE_MIN = date(2000, 1, 1)
_ANCHOR_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "into", "over", "after", "near",
    "ang", "mga", "sa", "ng", "ni", "si", "ay", "at", "na", "noong", "nitong", "para",
    "were", "was", "are", "has", "have", "had", "been", "being", "will", "would", "could",
})


def _is_plausible_pub_date(d: date, today: date) -> bool:
    return _PUB_DATE_MIN <= d <= today


def _parse_raw_pub_date(raw: object) -> date | None:
    text = str(raw or "").strip()
    if not text:
        return None
    m = re.match(r"^(\d{4})-(\d{1,2})-(\d{1,2})", text)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    from email.utils import parsedate_to_datetime
    try:
        dt = parsedate_to_datetime(text)
        return dt.date()
    except (TypeError, ValueError, IndexError):
        pass
    _, resolved, precision, _ = resolve_temporal_expression(text)
    if resolved and precision == "day" and re.fullmatch(r"\d{4}-\d{2}-\d{2}", resolved):
        try:
            return date.fromisoformat(resolved)
        except ValueError:
            return None
    return None


def extract_published_date(
    url: str,
    raw_tavily_date: object = None,
    title: str = "",
    snippet: str = "",
    as_of_date: date | None = None,
) -> tuple[str | None, str | None]:
    """Resolve publication date via tavily -> url_pattern -> text, rejecting implausible dates."""
    today = as_of_date or date.today()

    # 1. Tavily metadata
    d_tav = _parse_raw_pub_date(raw_tavily_date)
    if d_tav and _is_plausible_pub_date(d_tav, today):
        return d_tav.isoformat(), "tavily"

    # 2. URL date pattern (/YYYY/MM/DD/ or YYYY-MM-DD)
    for pat in (
        re.compile(r"/(19\d{2}|20[0-3]\d)[/-](\d{1,2})[/-](\d{1,2})(?=[/\-.?#]|$)"),
        re.compile(r"(?<!\d)(19\d{2}|20[0-3]\d)-(\d{2})-(\d{2})(?!\d)"),
    ):
        m = pat.search(str(url or ""))
        if m:
            try:
                d_url = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
                if _is_plausible_pub_date(d_url, today):
                    return d_url.isoformat(), "url_pattern"
            except ValueError:
                pass

    # 3. Title or snippet explicit calendar date (must include explicit 4-digit year)
    for text_part in (title, snippet):
        if not text_part:
            continue
        raw_expr, resolved, precision, _ = resolve_temporal_expression(text_part, today)
        if (
            resolved
            and precision == "day"
            and re.fullmatch(r"\d{4}-\d{2}-\d{2}", resolved)
            and re.search(r"\b(?:19\d{2}|20[0-3]\d)\b", raw_expr or "")
        ):
            try:
                d_txt = date.fromisoformat(resolved)
                if _is_plausible_pub_date(d_txt, today):
                    return d_txt.isoformat(), "text"
            except ValueError:
                pass

    return None, None

MAX_SNIPPET_CHARS = 3500
MAX_EXTRACTED_SNIPPET_CHARS = 8000
_TRACKING_PARAMS = {
    "amp", "amp_js_v", "usqp", "outputtype", "fbclid", "gclid", "mc_cid", "mc_eid",
}
_MONTH_NAMES = (
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "enero", "pebrero", "marso", "abril", "mayo", "hunyo", "hulyo", "agosto",
    "setyembre", "oktubre", "nobyembre", "disyembre",
)


def allowed_source(url: str) -> bool:
    parsed = urlparse(url)
    host = (parsed.hostname or '').lower()
    return parsed.scheme in {'http', 'https'} and not parsed.username and any(
        host == domain or host.endswith('.' + domain) for domain in settings.SEARCH_DOMAINS)


def source_tier_for_url(url: str) -> str:
    """Resolve the configured trust tier for a URL (longest matching domain first)."""
    host = (urlparse(url).hostname or "").lower()
    if not host:
        return "other"
    for domain, tier in sorted(settings.DOMAIN_TIER_MAP.items(), key=lambda item: len(item[0]), reverse=True):
        if host == domain or host.endswith("." + domain):
            return tier
    return "other"


def canonicalize_url(url: str) -> str:
    """Normalize URL for deduplication: strip /amp, tracking params, fragments, trailing slash."""
    parsed = urlparse(str(url or "").strip())
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = re.sub(r"(?:/amp|/amp/|\.amp)$", "", parsed.path, flags=re.IGNORECASE)
    if path != "/":
        path = path.rstrip("/")
    kept_query = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if not k.lower().startswith("utm_") and k.lower() not in _TRACKING_PARAMS
    ]
    query = urlencode(kept_query)
    return urlunparse((scheme, netloc, path, "", query, ""))


def _normalize_title_publisher(item: dict) -> tuple[str, str] | None:
    title = re.sub(r"[^\w\s]", "", str(item.get("title") or "").casefold())
    title = " ".join(title.split())
    pub = str(item.get("publisher") or urlparse(str(item.get("source_url") or "")).hostname or "").lower()
    pub = pub.removeprefix("www.")
    if title and pub:
        return title, pub
    return None


def deduplicate_evidence(items: list[dict]) -> list[dict]:
    """Deduplicate retrieved items by canonical URL and normalized (title, publisher)."""
    deduped = []
    seen_urls: set[str] = set()
    seen_title_pubs: set[tuple[str, str]] = set()
    for item in items:
        canon = canonicalize_url(item.get("source_url", ""))
        title_pub = _normalize_title_publisher(item)
        if canon and canon in seen_urls:
            continue
        if title_pub and title_pub in seen_title_pubs:
            continue
        if canon:
            seen_urls.add(canon)
        if title_pub:
            seen_title_pubs.add(title_pub)
        deduped.append(item)
    return deduped


def _tavily_time_params(understanding: ClaimUnderstanding | None, today: date | None = None) -> dict:
    if understanding is None:
        return {}
    ref = today or date.today()
    resolved = understanding.resolved_date
    if resolved:
        try:
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", resolved):
                d = date.fromisoformat(resolved)
                # Tavily's start_date/end_date drops brand-new breaking articles and results without parsed dates;
                # skip it for recent dates (<= 30 days) and let slot_comparison/verdict_rules check dates in Python.
                if d > ref or (ref - d).days <= 30:
                    # Recent or upcoming events: let Python compare dates; Tavily date filters drop
                    # brand-new articles and those without parsed dates.
                    return {}
                return {
                    "start_date": (d - timedelta(days=14)).isoformat(),
                    "end_date": (d + timedelta(days=30)).isoformat(),
                }
            if re.fullmatch(r"\d{4}-\d{2}", resolved):
                y, m = (int(x) for x in resolved.split("-"))
                first = date(y, m, 1)
                next_month = date(y + 1, 1, 1) if m == 12 else date(y, m + 1, 1)
                last = next_month - timedelta(days=1)
                return {
                    "start_date": (first - timedelta(days=14)).isoformat(),
                    "end_date": (last + timedelta(days=14)).isoformat(),
                }
            if re.fullmatch(r"\d{4}", resolved):
                return {
                    "start_date": f"{resolved}-01-01",
                    "end_date": f"{resolved}-12-31",
                }
        except ValueError:
            return {}
    if understanding.is_present_tense or understanding.claim_type == ClaimType.PERSON_STATUS:
        return {"time_range": "month"}
    return {}


def _is_recent_claim(understanding: ClaimUnderstanding | None, today: date | None = None) -> bool:
    """Claim about the last 30 days, the next 60 days, or the present."""
    if understanding is None:
        return False
    ref = today or date.today()
    resolved = understanding.resolved_date or ""
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", resolved):
        delta = (date.fromisoformat(resolved) - ref).days
        return -30 <= delta <= 60
    return not resolved and bool(understanding.is_present_tense)


def _needs_full_text(item: dict, understanding: ClaimUnderstanding | None) -> bool:
    """Read the whole article when the snippet lacks the claim's anchors, and always for a short roundup/LIST
    snippet on an announcement claim (a dateline such as "MANILA, Philippines" is not the per-city list)."""
    if (
        understanding is not None and understanding.claim_kind == "scheduled_announcement"
        and _ROUNDUP_TITLE_RE.search(str(item.get("title") or "")) and len(str(item.get("snippet") or "")) < 1500
    ):
        return True
    # An undated article cannot support anything until its text shows a publication date.
    if not item.get("published_date") and item.get("pub_date_source") is None and understanding is not None:
        return True
    return _snippet_lacks_anchors(item.get("snippet", ""), understanding)


def _snippet_lacks_anchors(snippet: str, understanding: ClaimUnderstanding | None) -> bool:
    if understanding is None:
        return False
    low = snippet.casefold()
    where = (understanding.slots.where or "").strip()
    if where:
        place_tokens = [
            tok.casefold()
            for tok in re.findall(r"[^\W\d_]{3,}", where)
            if tok.casefold() not in {"city", "province", "municipality", "metro"}
        ]
        if place_tokens and not any(tok in low for tok in place_tokens):
            return True
    when_text = (understanding.resolved_date or understanding.slots.when or "").strip()
    if when_text:
        has_year = bool(re.search(r"\b(?:19\d{2}|20[0-3]\d)\b", low))
        has_month = any(re.search(rf"\b{m}\b", low) for m in _MONTH_NAMES)
        has_iso = bool(re.search(r"\b\d{4}-\d{2}(?:-\d{2})?\b", low))
        if not (has_year or has_month or has_iso):
            return True
    return False


def _focused_extract_text(
    raw_text: str,
    understanding: ClaimUnderstanding | None,
    max_chars: int = MAX_EXTRACTED_SNIPPET_CHARS,
) -> str:
    cleaned = " ".join(str(raw_text or "").split())
    if len(cleaned) <= max_chars:
        return cleaned
    anchors: list[str] = []
    if understanding:
        if understanding.slots.where:
            anchors.extend(re.findall(r"[^\W\d_]{3,}", understanding.slots.where))
        if understanding.resolved_date:
            anchors.append(understanding.resolved_date[:4])
        if understanding.subject:
            anchors.extend(re.findall(r"[^\W\d_]{3,}", understanding.subject))
    low = cleaned.casefold()
    hit_positions = [low.find(a.casefold()) for a in anchors if low.find(a.casefold()) != -1]
    if not hit_positions:
        return cleaned[:max_chars]
    target = min(hit_positions)
    if target + 1200 <= max_chars:
        return cleaned[:max_chars]
    lead_chars = min(600, max_chars // 6)
    tail_budget = max_chars - lead_chars - 5
    start = max(lead_chars, target - tail_budget // 2)
    end = min(len(cleaned), start + tail_budget)
    start = max(lead_chars, end - tail_budget)
    return f"{cleaned[:lead_chars].rstrip()} ... {cleaned[start:end].strip()}"


def ensure_archive() -> Archive:
    archive = Archive(settings.ARCHIVE_PATH)
    archive.initialize()
    if not archive.records() and settings.ARCHIVE_SEED.exists():
        archive.import_records(load_records(settings.ARCHIVE_SEED))
    return archive


async def ensure_archive_vectors(archive: Archive | None = None) -> tuple[int, str | None]:
    """Ensure archive rows carry dense vectors matching the active model_signature."""
    if settings.EMBEDDING_PROVIDER == "none":
        return 0, None
    arch = archive or await asyncio.to_thread(ensure_archive)
    sig = model_signature()
    stale_rows = await asyncio.to_thread(arch.records_needing_vectors, sig)
    if not stale_rows:
        return 0, None
    texts = []
    for row in stale_rows:
        doc = json.loads(row["document"])
        texts.append(f"{doc.get('claim_text', '')}\n{doc.get('snippet', '')}")
    try:
        vectors = await embed_texts(texts, query=False)
    except (ImportError, httpx.HTTPError, ValueError, KeyError, RuntimeError, OSError) as exc:
        logger.warning("Archive vector indexing skipped (%s); using wording search.", type(exc).__name__)
        return 0, "Semantic matching is unavailable; archive results use wording matches."
    if not vectors or len(vectors) != len(stale_rows):
        return 0, "Semantic matching is unavailable; archive results use wording matches."
    for row, vec in zip(stale_rows, vectors):
        await asyncio.to_thread(arch.set_vector, row["id"], sig, vec)
    return len(stale_rows), None


async def archive_search(claim: str) -> tuple[list[dict], list[str]]:
    archive = await asyncio.to_thread(ensure_archive)
    notices, vector = [], None
    signature = model_signature()
    rows = await asyncio.to_thread(archive.records)
    has_vectors = any(row['embedding_model'] == signature and row['embedding'] for row in rows)
    if has_vectors:
        try:
            vector = await embed_text(claim)
        except (httpx.HTTPError, ValueError, KeyError, ImportError, OSError, RuntimeError) as exc:
            # Developer-level detail, not something about the claim: log it (error type only), do not show it.
            logger.info("Archive semantic matching unavailable (%s); using wording matches.", type(exc).__name__)
    # Without vectors the archive is searched by wording; that is the normal default and is not shown to users.
    items = await asyncio.to_thread(archive.search, claim, vector, signature, settings.MAX_EVIDENCE)
    for item in items:
        item.setdefault("source_tier", source_tier_for_url(str(item.get("source_url", ""))))
    return items, notices


async def semantic_rerank_evidence(
    claim: str,
    items: list[dict],
    top_k: int | None = None,
    force: bool = False,
) -> tuple[list[dict], list[str]]:
    """Score all deduplicated candidates by cosine similarity for relevance ordering before slicing."""
    if (not force and not settings.RERANK_ENABLED) or settings.EMBEDDING_PROVIDER == "none" or len(items) <= 1:
        return items, []
    pool = [dict(item) for item in items]
    doc_texts = [
        f"{item.get('title', '')}\n{str(item.get('snippet') or '')[:1200]}".strip()
        for item in pool
    ]
    try:
        claim_vec = await embed_text(claim, query=True)
        doc_vecs = await embed_texts(doc_texts, query=False)
    except (ImportError, httpx.HTTPError, ValueError, KeyError, RuntimeError, OSError) as exc:
        logger.warning("Semantic reranking skipped (%s); keeping retrieval order.", type(exc).__name__)
        return items, ["Semantic reranking is unavailable; keeping retrieval order."]
    if not claim_vec or not doc_vecs or len(doc_vecs) != len(pool):
        return items, []
    for item, vec in zip(pool, doc_vecs):
        item["semantic_score"] = round(cosine_similarity(claim_vec, vec), 4)
    # Exact archive matches stay anchored first; semantic similarity only orders relevance, never verdicts.
    pool.sort(
        key=lambda item: (
            1 if item.get("match_method") == "exact" else 0,
            float(item.get("semantic_score") or 0.0),
        ),
        reverse=True,
    )
    return pool, []


async def _tavily_search_query(
    client: httpx.AsyncClient,
    query: str,
    time_params: dict,
    search_depth: str = "basic",
    topic: str = "general",
    include_domains: list[str] | None = None,
) -> list[dict]:
    safe_query = sanitize_query(query, MAX_QUERY_CHARS)
    payload = {
        'query': safe_query,
        'topic': topic,
        'max_results': settings.SEARCH_MAX_RESULTS,
        'search_depth': search_depth,
        'include_domains': include_domains if include_domains is not None else settings.SEARCH_DOMAINS,
        'include_answer': False,
        'include_raw_content': False,
        'include_published_date': True,
        **time_params,
    }
    response = await client.post(
        'https://api.tavily.com/search',
        headers={'Authorization': f'Bearer {settings.SEARCH_API_KEY}'},
        json=payload,
    )
    response.raise_for_status()
    items = response.json().get('results', [])
    evidence = []
    for item in items:
        url = item.get('url', '')
        if not allowed_source(url) or not item.get('content'):
            continue
        title_str = str(item.get('title') or url)[:500]
        snip_str = str(item['content'])[:MAX_SNIPPET_CHARS]
        pub_host = urlparse(url).hostname or ""
        pub_date, pub_source = extract_published_date(
            url,
            raw_tavily_date=item.get('published_date'),
            title=title_str,
            snippet=snip_str,
        )
        record_live_pubdate(pub_host, pub_source)
        evidence.append({
            'id': 'web-' + hashlib.sha256(url.encode()).hexdigest()[:16],
            'title': title_str,
            'source_url': url,
            'publisher': pub_host,
            'published_date': pub_date,
            'pub_date_source': pub_source,
            'source_tier': source_tier_for_url(url),
            'snippet': snip_str,
            'source_type': 'web_search',
            'relevance': 'contextual',
            'match_method': 'web',
        })
    return evidence


def _has_extract_budget(deadline_monotonic: float | None) -> bool:
    if deadline_monotonic is None:
        return True
    min_extract = float((settings.VERDICT_POLICY or {}).get("time_budget", {}).get("min_extract_seconds", 12.0))
    return (deadline_monotonic - time.monotonic()) >= min_extract


async def _enrich_with_extract(
    client: httpx.AsyncClient,
    items: list[dict],
    understanding: ClaimUnderstanding | None,
    deadline_monotonic: float | None = None,
    extract_budget: ExtractBudget | None = None,
) -> list[str]:
    if not _has_extract_budget(deadline_monotonic):
        return ["Skipped full-text extraction due to time budget."]
    candidates = [
        item for item in items[:3]
        if not item.get("full_text_fetched")
        and item.get("source_type") != "local_archive"
        and item.get("source_url")
        and _needs_full_text(item, understanding)
    ]
    if not candidates:
        return []
    budget = extract_budget if extract_budget is not None else ExtractBudget(max_calls=settings.MAX_EXTRACT_CALLS_PER_CLAIM)
    if not budget.try_consume():
        return ["Skipped full-text extraction due to per-claim extract cap."]
    urls = [item["source_url"] for item in candidates]
    try:
        response = await asyncio.wait_for(
            client.post(
                "https://api.tavily.com/extract",
                headers={"Authorization": f"Bearer {settings.SEARCH_API_KEY}"},
                json={"urls": urls, "extract_depth": "basic", "format": "text"},
            ),
            timeout=settings.EXTRACT_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        extracted = {
            canonicalize_url(res.get("url", "")): str(res.get("raw_content") or "")
            for res in response.json().get("results", [])
            if res.get("url") and res.get("raw_content")
        }
        for item in candidates:
            raw = extracted.get(canonicalize_url(item["source_url"]))
            if raw:
                item["snippet"] = _focused_extract_text(raw, understanding, MAX_EXTRACTED_SNIPPET_CHARS)
                item["full_text_fetched"] = True
                if not item.get("published_date"):
                    # The page text often carries the byline date that the search result lacked.
                    pub_date, pub_source = extract_published_date(
                        item["source_url"], None, str(item.get("title") or ""), raw[:3000],
                    )
                    if pub_date:
                        item["published_date"] = pub_date
                        item["pub_date_source"] = pub_source
        return []
    except (asyncio.TimeoutError, httpx.HTTPError, ValueError, KeyError, TypeError):
        return ["Full-text extraction timed out or failed; using search snippets."]


async def enrich_evidence_with_extract(
    items: list[dict],
    understanding: ClaimUnderstanding | None,
    deadline_monotonic: float | None = None,
    extract_budget: ExtractBudget | None = None,
) -> list[str]:
    """Pre-evaluation /extract enrichment for surviving items lacking anchors, respecting time & extract caps."""
    if not settings.SEARCH_API_KEY or not items or understanding is None:
        return []
    if not _has_extract_budget(deadline_monotonic):
        return ["Skipped full-text extraction due to time budget."]
    # Roundup/LIST articles (class suspensions, advisories) name the place only in their body: read those first.
    # Then undated matches: reading them is what lets a second outlet qualify.
    ranked = sorted(items, key=lambda it: (
        0 if _ROUNDUP_TITLE_RE.search(str(it.get("title") or "")) else 1,
        0 if not it.get("published_date") else 1,
    ))
    needs = [
        item for item in ranked
        if not item.get("full_text_fetched")
        and item.get("source_type") != "local_archive"
        and item.get("source_url")
        and _needs_full_text(item, understanding)
    ][:3]
    if not needs:
        return []
    async with httpx.AsyncClient(timeout=settings.EXTRACT_TIMEOUT_SECONDS) as client:
        return await _enrich_with_extract(
            client,
            needs,
            understanding,
            deadline_monotonic=deadline_monotonic,
            extract_budget=extract_budget,
        )


_SYNONYM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"slain", "killed", "dead", "died", "patay", "pinaslang", "nasawi", "namatay", "pumanaw"}),
    frozenset({"injured", "wounded", "hurt", "sugatan", "nasugatan"}),
    frozenset({"gun", "guns", "shooting", "shot", "gunfire", "baril", "pamamaril"}),
    frozenset({"attack", "attacks", "ambush", "atake", "pananambang"}),
    frozenset({"approved", "passed", "signed", "enacted", "inaprubahan", "pinirmahan"}),
    frozenset({"arrested", "detained", "jailed", "arestado", "nakulong", "inaresto"}),
    frozenset({"face", "faces", "facing", "haharap", "haharapin", "humarap"}),
    frozenset({"earthquake", "lindol", "quake"}),
    frozenset({"rice", "bigas"}),
    frozenset({"vaccine", "vaccines", "vaccination", "bakuna"}),
    frozenset({"resigned", "resign", "resignation", "nagbitiw"}),
    frozenset({"testify", "testifies", "testimony", "witness", "testigo", "tumestigo"}),
)


_ROUNDUP_TITLE_RE = re.compile(
    r"^\s*(?:LIST|LISTAHAN|ADVISORY|ADVISORIES)\b|class\s+suspensions?|walang\s+pasok|suspension\s+of\s+classes|\bround-?up\b",
    re.IGNORECASE,
)


_CLASS_TOPIC_RE = re.compile(r"class|klase|pasok|suspen|school|eskwela|paaralan|deped|work", re.IGNORECASE)


def _anchor_tokens(claim: str, understanding: ClaimUnderstanding | None) -> list[str]:
    anchor_src = claim
    if understanding and understanding.subject:
        anchor_src = f"{anchor_src} {understanding.subject}"
    if understanding and getattr(understanding, "subject_canonical", ""):
        anchor_src = f"{anchor_src} {understanding.subject_canonical}"
    if understanding and understanding.slots.where:
        anchor_src = f"{anchor_src} {understanding.slots.where}"
    tokens = [
        tok
        for tok in re.findall(r"[^\W\d_]{3,}|\d+(?:[.,]\d+)?", anchor_src.casefold())
        if tok not in _ANCHOR_STOPWORDS and not is_title(tok)
    ]
    # The clear English restatement and its key terms let English articles anchor a Filipino/Taglish claim.
    if understanding is not None:
        clear = f"{understanding.canonical_claim} {' '.join(understanding.key_terms)}"
        tokens.extend(
            tok for tok in re.findall(r"[^\W\d_]{3,}", clear.casefold())
            if tok not in _ANCHOR_STOPWORDS and tok not in _MONTH_NAMES and not is_title(tok)
        )
    return list(dict.fromkeys(tokens))


def _token_hit(tok: str, haystack: str) -> bool:
    if re.search(rf"(?<!\w){re.escape(tok)}(?!\w)", haystack):
        return True
    # inflections: suspension/suspensions, class/classes/classified-free prefix match with a short ending
    stem = re.sub(r"(?:ing|ed|es|s|e)$", "", tok) if len(tok) >= 6 else tok
    if len(stem) >= 4 and re.search(rf"(?<!\w){re.escape(stem)}\w{{0,4}}(?!\w)", haystack):
        return True
    for group in _SYNONYM_GROUPS:
        if tok in group and any(re.search(rf"(?<!\w){re.escape(alt)}(?!\w)", haystack) for alt in group if alt != tok):
            return True
    return False


def score_relevance(
    item: dict,
    claim: str,
    understanding: ClaimUnderstanding | None,
    today: date | None = None,
) -> float:
    """Cheap lexical relevance used to rank candidates when semantic reranking is unavailable."""
    ref = today or date.today()
    tokens = _anchor_tokens(claim, understanding)
    title = str(item.get("title") or "").casefold()
    snippet = str(item.get("snippet") or "").casefold()
    score = 0.0
    if tokens:
        title_hits = sum(1 for t in tokens if _token_hit(t, title))
        body_hits = sum(1 for t in tokens if _token_hit(t, snippet))
        score += (2 * title_hits + body_hits) / (3 * len(tokens))
    if understanding is not None:
        pid = getattr(understanding, "subject_person_id", "")
        if pid and pid in resolve_people(f"{item.get('title', '')} {item.get('snippet', '')}"):
            score += 1.0
        where = (understanding.slots.where or "").strip().casefold()
        if len(where) >= 4 and where in f"{title} {snippet}":
            score += 0.5
        pub = item.get("published_date")
        try:
            pub_d = date.fromisoformat(str(pub)[:10]) if pub else None
        except ValueError:
            pub_d = None
        resolved = understanding.resolved_date or ""
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", resolved):
            if _text_mentions_date(f"{item.get('title', '')} {item.get('snippet', '')}", resolved):
                score += 1.5  # the article names the claim's exact day
            if pub_d:
                gap = (date.fromisoformat(resolved) - pub_d).days  # > 0: published before the event
                if -3 <= gap <= 14:
                    score += 0.5
                elif gap > 60 or gap < -45:
                    score -= 0.75  # coverage far from the event date (older background, later retrospectives)
        elif pub_d and not resolved and 0 <= (ref - pub_d).days <= 14:
            score += 0.5
    if item.get("source_tier") in {"fact_checker", "official_lgu"}:
        score += 0.3
    return round(score, 4)


def select_diverse(items: list[dict], k: int, max_per_group: int = 2) -> list[dict]:
    """Pick up to k items by score, capping any one publisher group in the first pass.

    Archive items are always kept; a fact-checker/official item is guaranteed a slot when present.
    """
    from services.verdict_rules import publisher_group_for_url

    if len(items) <= k:
        return list(items)
    ordered = sorted(
        items,
        key=lambda it: (
            1 if it.get("match_method") == "exact" else 0,
            1 if it.get("source_type") == "local_archive" else 0,
            float(it.get("semantic_score") or 0.0) + float(it.get("relevance_score") or 0.0),
        ),
        reverse=True,
    )

    def group(it: dict) -> str:
        return publisher_group_for_url(str(it.get("source_url") or "")) or str(it.get("publisher") or "")

    chosen: list[dict] = []
    counts: dict[str, int] = {}
    for it in ordered:
        if len(chosen) >= k:
            break
        g = group(it)
        if it.get("source_type") == "local_archive" or counts.get(g, 0) < max_per_group:
            chosen.append(it)
            counts[g] = counts.get(g, 0) + 1
    top_tier = [it for it in ordered if it.get("source_tier") in {"fact_checker", "official_lgu"}]
    if top_tier and not any(any(it is c for c in chosen) for it in top_tier):
        if len(chosen) >= k:
            for idx in range(len(chosen) - 1, -1, -1):
                if chosen[idx].get("source_type") != "local_archive":
                    chosen.pop(idx)
                    break
        chosen.append(top_tier[0])
    for it in ordered:
        if len(chosen) >= k:
            break
        if not any(it is c for c in chosen):
            chosen.append(it)
    # Present outlets in round-robin order (best item of each group first) so the evaluator sees
    # different publishers near the top instead of one outlet's stories back to back.
    rank = {id(it): idx for idx, it in enumerate(ordered)}
    chosen.sort(key=lambda it: rank[id(it)])
    seen_in_group: dict[str, int] = {}
    position: dict[int, tuple[int, int]] = {}
    for it in chosen:
        g = group(it)
        position[id(it)] = (seen_in_group.get(g, 0), rank[id(it)])
        seen_in_group[g] = seen_in_group.get(g, 0) + 1
    return sorted(chosen, key=lambda it: position[id(it)])


def _filter_low_anchor_overlap(
    claim: str,
    items: list[dict],
    understanding: ClaimUnderstanding | None,
) -> tuple[list[dict], list[dict]]:
    """Drop obvious off-topic hits before MAX_EVIDENCE truncation, recording low_anchor_overlap."""
    if not items:
        return [], []
    anchor_tokens = _anchor_tokens(claim, understanding)
    if len(anchor_tokens) < 2:
        return items, []

    kept: list[dict] = []
    dropped: list[dict] = []
    class_announcement = bool(
        understanding is not None and understanding.claim_kind == "scheduled_announcement"
        and re.search(r"class|klase|pasok|school", f"{claim} {understanding.canonical_claim}", re.I)
    )
    for item in items:
        if item.get("match_method") in {"exact", "vector"} or item.get("source_type") == "local_archive":
            kept.append(item)
            continue
        haystack = f"{item.get('title', '')} {item.get('snippet', '')}".casefold()
        if class_announcement and _ROUNDUP_TITLE_RE.search(str(item.get("title") or "")):
            kept.append(item)  # roundups name the place in their body, which is read by full-text extraction
            continue
        if class_announcement and not _CLASS_TOPIC_RE.search(haystack):
            dropped.append({"id": item.get("id", ""), "source_url": item.get("source_url", ""),
                            "title": item.get("title", ""), "publisher": item.get("publisher", ""),
                            "mismatch_slots": [], "reason": "off_topic_for_announcement"})
            continue
        hits = sum(1 for tok in anchor_tokens if _token_hit(tok, haystack))
        # Require at least 2 anchor hits when claim has >= 4 anchors (or 1 when very short),
        # unless a multi-word place or subject phrase matches verbatim.
        min_hits = 2 if len(anchor_tokens) >= 4 else 1
        is_pdf = urlparse(str(item.get("source_url") or "")).path.lower().endswith(".pdf")
        if is_pdf:
            min_hits = max(min_hits, min(len(anchor_tokens), max(3, (len(anchor_tokens) + 1) // 2)))
        place_hit = bool(
            understanding
            and understanding.slots.where
            and len(understanding.slots.where.strip()) >= 4
            and understanding.slots.where.strip().casefold() in haystack
        )
        if hits >= min_hits or (hits >= 1 and place_hit and not is_pdf):
            kept.append(item)
        else:
            dropped.append(
                {
                    "id": item.get("id", ""),
                    "source_url": item.get("source_url", ""),
                    "title": item.get("title", ""),
                    "publisher": item.get("publisher", ""),
                    "mismatch_slots": [],
                    "reason": "low_anchor_overlap",
                }
            )
    return kept, dropped


async def web_search(
    claim: str,
    understanding: ClaimUnderstanding | None = None,
    deadline_monotonic: float | None = None,
    extract_budget: ExtractBudget | None = None,
) -> tuple[list[dict], list[str]]:
    if not settings.SEARCH_API_KEY:
        return [], ['Live search is not configured; only the local archive was searched.']

    use_news_topic = bool(
        understanding
        and understanding.claim_type in {ClaimType.EVENT, ClaimType.POLICY, ClaimType.STATISTIC}
    )
    news_and_fc_domains = list(
        dict.fromkeys(
            (settings.SOURCE_TIERS.get("national_news") or [])
            + (settings.SOURCE_TIERS.get("fact_checker") or [])
            + (settings.SOURCE_TIERS.get("state_media") or [])
            + (settings.SOURCE_TIERS.get("other") or [])
        )
    )
    gov_fc_domains = list(
        dict.fromkeys(
            (settings.SOURCE_TIERS.get("official_lgu") or [])
            + (settings.SOURCE_TIERS.get("fact_checker") or [])
            + (settings.SOURCE_TIERS.get("state_media") or [])
        )
    )

    if understanding is None:
        queries = [sanitize_query(claim, MAX_QUERY_CHARS)]
        time_params = {}
    else:
        if understanding.claim_type == ClaimType.PERSON_STATUS:
            combined = [*understanding.queries[:2], *understanding.opposite_queries[:2]]
            queries = list(dict.fromkeys(combined))[:4]
        else:
            queries = list(dict.fromkeys(understanding.queries[:3]))[:3]
        if not queries:
            queries = [sanitize_query(claim, MAX_QUERY_CHARS)]
        time_params = _tavily_time_params(understanding)

    # Pair each query with its appropriate Tavily topic:
    # - primary query on "news" across all allowed domains
    # - primary query on "general" scoped to news/fact-checker/state-media/regional domains (avoids stale .gov.ph PDFs drowning breaking news)
    # - optional gov.ph/fact-checker follow-up for policy/statistic or agency claims
    query_specs: list[tuple[str, str, list[str] | None]] = []
    # A stable, English-leaning, dated query that does not depend on the model's query wording.
    anchor_q = build_anchor_query(claim, understanding) if understanding is not None else ""
    if anchor_q and anchor_q.casefold() in {q.casefold() for q in queries}:
        anchor_q = ""
    if use_news_topic:
        query_specs.append((queries[0], "news", None))
        # Tavily's "news" topic tends to return a single Philippine outlet; "general" searches across all
        # allowed domains restore outlet diversity.
        if anchor_q:
            query_specs.append((anchor_q, "general", None))
        agency_hint = bool(re.search(r"\b(?:gov|doh|dswd|deped|dpwh|comelec|dilg|bsp|malacanang|senate|congress|coa|pnp)\b", claim, re.I))
        if gov_fc_domains and (
            understanding.claim_type in {ClaimType.POLICY, ClaimType.STATISTIC} or agency_hint
        ):
            gov_q = queries[1] if len(queries) >= 2 else queries[0]
            query_specs.append((gov_q, "general", gov_fc_domains))
        else:
            query_specs.append((queries[1] if len(queries) >= 2 else queries[0], "general", None))
            if len(queries) >= 3 and understanding.claim_kind in {"scheduled_announcement", "ongoing_state"}:
                query_specs.append((queries[2], "general", None))  # second kind-specific query
    else:
        for q in queries:
            query_specs.append((q, "general", None))
        if anchor_q and len(query_specs) < 3:
            query_specs.append((anchor_q, "general", None))

    # Always look for an existing fact-check of the claim (feeds contradiction), within a 4-call cap.
    fact_checkers = list(settings.SOURCE_TIERS.get("fact_checker") or [])
    wants_fact_check = understanding is not None and understanding.claim_kind != "scheduled_announcement"
    if fact_checkers and wants_fact_check and len(query_specs) < 4:
        if not any(dom == fact_checkers for _, _, dom in query_specs):
            query_specs.append((queries[0], "general", fact_checkers))
    query_specs = query_specs[:4]

    # Recent or upcoming claims: limit broad "general" searches to the last month so older coverage of
    # the same people does not crowd out current reports. News and fact-check searches stay unfiltered.
    recent = _is_recent_claim(understanding)

    def _spec_time(topic: str, domains: list[str] | None) -> dict:
        if time_params or not recent or topic != "general" or domains == fact_checkers:
            return time_params
        return {"time_range": "month"}

    warnings: list[str] = []
    async with httpx.AsyncClient(timeout=settings.PROVIDER_TIMEOUT_SECONDS) as client:
        if len(query_specs) == 1:
            q0, top0, dom0 = query_specs[0]
            evidence = await _tavily_search_query(client, q0, _spec_time(top0, dom0), topic=top0, include_domains=dom0)
        else:
            batches = await asyncio.gather(
                *(
                    _tavily_search_query(client, q, _spec_time(top, dom), topic=top, include_domains=dom)
                    for q, top, dom in query_specs
                ),
                return_exceptions=True,
            )
            evidence = []
            failures = [b for b in batches if isinstance(b, Exception)]
            if len(failures) == len(batches):
                raise failures[0]
            if failures:
                warnings.append("Some live search queries failed; partial search results are shown.")
            for batch in batches:
                if not isinstance(batch, Exception):
                    evidence.extend(batch)
        evidence = deduplicate_evidence(evidence)
    return evidence, warnings


async def retrieve_evidence(
    claim: str,
    understanding: ClaimUnderstanding | None = None,
    deadline_monotonic: float | None = None,
    extract_budget: ExtractBudget | None = None,
    extra_evidence: list[dict] | None = None,
) -> dict:
    if understanding is None and deadline_monotonic is None and extract_budget is None:
        web_coro = web_search(claim)
    else:
        web_coro = web_search(
            claim,
            understanding,
            deadline_monotonic=deadline_monotonic,
            extract_budget=extract_budget,
        )
    results = await asyncio.gather(
        archive_search(claim),
        web_coro,
        return_exceptions=True,
    )
    evidence, warnings = [], []
    for name, result in zip(('Archive search', 'Live search'), results):
        if isinstance(result, Exception):
            warnings.append(f'{name} failed; results from that source are unavailable.')
            continue
        items, notices = result
        warnings.extend(notices)
        evidence.extend(items)
    # Headline-match candidates that were close but not decisive join the normal evidence pool.
    evidence.extend(dict(item) for item in (extra_evidence or []))
    deduped = deduplicate_evidence(evidence)
    relevant, low_overlap_discarded = _filter_low_anchor_overlap(claim, deduped, understanding)
    if relevant and understanding is not None:
        warnings.extend(
            await enrich_evidence_with_extract(
                relevant,
                understanding,
                deadline_monotonic=deadline_monotonic,
                extract_budget=extract_budget,
            )
        )
    for item in relevant:
        item["relevance_score"] = score_relevance(item, claim, understanding)
    reranked, rerank_warnings = await semantic_rerank_evidence(claim, relevant)
    warnings.extend(rerank_warnings)
    max_per_group = int((settings.VERDICT_POLICY or {}).get("max_per_publisher_group", 2))
    selected = select_diverse(reranked, settings.MAX_EVIDENCE, max_per_group)
    for index, item in enumerate(selected, 1):
        item['archive_id'] = item['id']
        item['id'] = f'S{index}'
    return {'evidence': selected, 'warnings': warnings, 'discarded': low_overlap_discarded}
