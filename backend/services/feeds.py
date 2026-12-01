"""RSS/Atom headline feeds of trusted outlets -> local headline index.

Stdlib XML only. Feeds are untrusted input: DOCTYPE/ENTITY declarations are rejected before parsing,
bodies are size-capped, links must pass the trusted-source check, and nothing is logged except
counts and error types.
"""
from __future__ import annotations

import asyncio
import hashlib
import html
import json
import logging
import re
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlparse

import httpx

from config import settings
from db.headlines import HeadlineIndex

logger = logging.getLogger("unfake")

USER_AGENT = "UnFake/0.5 (+local research tool)"
_MANILA = timezone(timedelta(hours=8))

# Sections that are opinion, advertising or satire: never used to confirm that something was reported.
EXCLUDED_SECTIONS = frozenset({
    "opinion", "opinions", "editorial", "editorials", "column", "columns", "columnists", "commentary",
    "sponsored", "branded", "brandedcontent", "branded-content", "advertorial", "partner-content",
    "satire", "blogs", "blog", "letters", "lifestyle-opinion",
})

_OUTLET_SUFFIX_RE = re.compile(
    r"\s*[|–—-]\s*(?:philstar\.com|pilipino star ngayon|gma news online|gma news|gmanetwork\.com|"
    r"inquirer\.net|inquirer|rappler|the manila times|manila times|abs-cbn news|abs-cbn|"
    r"philippine news agency|pna|vera files|tsek\.ph|businessworld(?: online)?|mindanews|sunstar|"
    r"manila bulletin)\s*$",
    re.IGNORECASE,
)
_TAG_RE = re.compile(r"<[^>]+>")
_FALSE_RE = re.compile(
    r"\b(?:false|fake|hoax|peke|hindi totoo|di totoo|not true|no basis|walang batayan|fabricated|doctored)\b",
    re.IGNORECASE,
)
_MISLEADING_RE = re.compile(
    r"\b(?:misleading|nakaliligaw|mali|inaccurate|missing context|out of context)\b", re.IGNORECASE
)
_FC_PREFIX_RE = re.compile(r"^\s*(?:vera files )?(?:fact[\s-]*check|fact[\s-]*sheet)\b", re.IGNORECASE)

FEED_STATUS: dict = {"last_refresh_at": None, "feeds": {}}


# ---------- text cleanup ----------

def strip_html(text: str) -> str:
    return " ".join(html.unescape(_TAG_RE.sub(" ", html.unescape(str(text or "")))).replace(" ", " ").split())


def clean_title(title: str) -> str:
    text = strip_html(title)
    previous = None
    while previous != text:  # strip chained suffixes such as " | Philstar.com | Pilipino Star Ngayon"
        previous = text
        text = _OUTLET_SUFFIX_RE.sub("", text).strip()
    return text


# Fact-checkers write the verdict word in capitals inside the headline ("... NOT representing ...").
_FALSE_CAPS_RE = re.compile(r"\b(?:FALSE|FAKE|HOAX|PEKE|NO|NOT|NEVER|HINDI|WALANG|WALA)\b")
_MISLEADING_CAPS_RE = re.compile(r"\b(?:MISLEADING|MALI)\b")
_FALSE_LEAD_RE = re.compile(
    r"^\s*(?:(?:vera files )?fact[\s-]*check\s*[:\-]\s*)?(?:false|fake|hoax|peke|hindi totoo|not true|no basis)\b",
    re.IGNORECASE,
)
_MISLEADING_LEAD_RE = re.compile(
    r"^\s*(?:(?:vera files )?fact[\s-]*check\s*[:\-]\s*)?(?:misleading|nakaliligaw|mali)\b", re.IGNORECASE
)


def detect_fact_check(title: str, tier: str, summary: str = "") -> tuple[bool, str]:
    """(is_fact_check, rating) where rating is false|misleading|'' (unknown or not a rating).

    A rating needs the verdict in verdict position: a capitalized verdict word, or a leading marker such
    as "FALSE:" / "Fact check: Hindi totoo". Analyses with the word in running text ("20 months of false
    claims about ...") are fact-check articles but carry no rating.
    """
    is_fc = tier == "fact_checker" or bool(_FC_PREFIX_RE.search(title))
    if not is_fc:
        return False, ""
    head = title[:140]
    if _FALSE_CAPS_RE.search(head) or _FALSE_LEAD_RE.search(head):
        return True, "false"
    if _MISLEADING_CAPS_RE.search(head) or _MISLEADING_LEAD_RE.search(head):
        return True, "misleading"
    return True, ""


_FC_PREFIX_STRIP_RE = re.compile(
    r"^\s*(?:VERA FILES\s+)?(?:FACT[\s-]*CHECK|FACT[\s-]*SHEET)\s*[:\-–—]*\s*", re.IGNORECASE
)
_FC_VERDICT_WORDS_RE = re.compile(
    r"\b(?:FALSE|FAKE|HOAX|MISLEADING|NO|NOT|NEVER|HINDI|TOTOO|PEKE|MALI|WALANG|WALA)\b"
)


def strip_fact_check_markers(title: str) -> str:
    """The claim a fact-check headline rates: prefix and capitalized verdict words removed.

    "Kim Kardashian NOT representing Sara Duterte" -> "Kim Kardashian representing Sara Duterte".
    """
    text = _FC_PREFIX_STRIP_RE.sub("", str(title or ""))
    text = _FC_VERDICT_WORDS_RE.sub(" ", text)
    return " ".join(text.split())


def section_tokens(url: str, categories: list[str]) -> str:
    segments = [s.lower() for s in urlparse(url).path.split("/") if s][:2]
    cats = [re.sub(r"[^a-z]+", "-", c.lower()).strip("-") for c in categories]
    return " ".join(dict.fromkeys([*segments, *cats]))


def is_excluded_section(section: str) -> bool:
    return any(tok in EXCLUDED_SECTIONS for tok in str(section or "").split())


# ---------- parsing ----------

def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _parse_date(raw: str | None, today: date | None = None) -> str | None:
    text = str(raw or "").strip()
    if not text:
        return None
    moment = None
    try:
        moment = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        try:
            moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    if moment is None:
        return None
    if moment.tzinfo is not None:
        moment = moment.astimezone(_MANILA)
    parsed = moment.date()
    ref = today or datetime.now(_MANILA).date()
    if parsed > ref + timedelta(days=1) or parsed < date(2000, 1, 1):
        return None
    return parsed.isoformat()


def parse_feed(xml_bytes: bytes) -> list[dict]:
    """Parse RSS 2.0 / Atom into raw dicts: title, link, description, published, categories."""
    head = xml_bytes[:4096].upper()
    if b"<!DOCTYPE" in head or b"<!ENTITY" in head or b"<!ENTITY" in xml_bytes.upper():
        raise ValueError("DOCTYPE/ENTITY declarations are not allowed")
    root = ET.fromstring(xml_bytes)
    items: list[dict] = []
    for node in root.iter():
        if _local(node.tag) not in {"item", "entry"}:
            continue
        raw = {"title": "", "link": "", "description": "", "published": "", "categories": []}
        for child in node:
            name = _local(child.tag)
            text = (child.text or "").strip()
            if name == "title":
                raw["title"] = text
            elif name == "link":
                if not raw["link"] and child.attrib.get("rel", "alternate") == "alternate":
                    raw["link"] = child.attrib.get("href") or text
            elif name in {"description", "summary", "content", "encoded"} and not raw["description"]:
                raw["description"] = text
            elif name in {"pubDate", "published", "updated", "date"} and not raw["published"]:
                raw["published"] = text
            elif name == "category":
                label = child.attrib.get("term") or text
                if label:
                    raw["categories"].append(label)
        items.append(raw)
    return items


def normalize_item(raw: dict, feed_publisher: str, today: date | None = None) -> dict | None:
    """Raw feed item -> index row, or None when it is unusable or from an untrusted host."""
    from services.retrieval import allowed_source, canonicalize_url, source_tier_for_url
    from services.verdict_rules import publisher_group_for_url

    link = str(raw.get("link") or "").strip()
    title = clean_title(raw.get("title") or "")
    if not link or not title or not allowed_source(link):
        return None
    canonical = canonicalize_url(link)
    host = (urlparse(link).hostname or feed_publisher).lower().removeprefix("www.")
    tier = source_tier_for_url(link)
    summary = strip_html(raw.get("description") or "")
    is_fc, rating = detect_fact_check(title, tier, summary)
    return {
        "id": hashlib.sha256(canonical.encode()).hexdigest()[:16],
        "url": link,
        "canonical_url": canonical,
        "publisher": host,
        "publisher_group": publisher_group_for_url(link),
        "source_tier": tier,
        "title": title[:500],
        "summary": summary[:1000],
        "published_at": _parse_date(raw.get("published"), today),
        "section": section_tokens(link, raw.get("categories") or []),
        "is_fact_check": is_fc,
        "fc_rating": rating,
    }


# ---------- fetching ----------

def load_feeds(path: Path | None = None) -> list[dict]:
    target = path or settings.FEEDS_PATH
    try:
        data = json.loads(Path(target).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [f for f in data.get("feeds", []) if f.get("enabled") and f.get("url")]


async def _read_capped(client: httpx.AsyncClient, url: str, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    async with client.stream("GET", url) as response:
        response.raise_for_status()
        async for chunk in response.aiter_bytes():
            total += len(chunk)
            if total > max_bytes:
                raise ValueError("feed body too large")
            chunks.append(chunk)
    return b"".join(chunks)


async def fetch_feed(client: httpx.AsyncClient, feed: dict) -> list[dict]:
    body = await _read_capped(client, feed["url"], settings.FEED_MAX_BYTES)
    items = []
    for raw in parse_feed(body):
        row = normalize_item(raw, feed["publisher"])
        if row:
            items.append(row)
    return items


async def refresh_all(index: HeadlineIndex, feeds: list[dict] | None = None, client: httpx.AsyncClient | None = None) -> dict:
    """Refresh every enabled feed. Never raises; returns {feed_url: item_count | 'error:<Type>'}."""
    feeds = load_feeds() if feeds is None else feeds
    summary: dict[str, object] = {}
    owns_client = client is None
    client = client or httpx.AsyncClient(
        timeout=settings.FEED_TIMEOUT_SECONDS, follow_redirects=True, headers={"User-Agent": USER_AGENT}
    )
    semaphore = asyncio.Semaphore(4)

    async def one(feed: dict):
        async with semaphore:
            try:
                items = await fetch_feed(client, feed)
                written = await asyncio.to_thread(index.upsert, items)
                summary[feed["url"]] = written
            except (httpx.HTTPError, ET.ParseError, ValueError, OSError) as exc:
                summary[feed["url"]] = f"error:{type(exc).__name__}"

    try:
        await asyncio.gather(*(one(f) for f in feeds))
        try:
            await asyncio.to_thread(index.prune, settings.HEADLINE_RETENTION_DAYS)
        except Exception as exc:  # pruning must never break a refresh
            logger.warning("Headline prune skipped (%s).", type(exc).__name__)
    finally:
        if owns_client:
            await client.aclose()
    FEED_STATUS["last_refresh_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    FEED_STATUS["feeds"] = summary
    return summary


async def run_refresher(index: HeadlineIndex, stop_event: asyncio.Event) -> None:
    """Refresh immediately, then every FEED_REFRESH_MINUTES until stop_event is set."""
    while not stop_event.is_set():
        try:
            result = await refresh_all(index)
            failed = sum(1 for v in result.values() if isinstance(v, str))
            logger.info("Headline feeds refreshed: %d feeds, %d failed.", len(result), failed)
        except Exception as exc:  # the loop must survive anything
            logger.warning("Headline refresh skipped (%s).", type(exc).__name__)
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=max(60.0, settings.FEED_REFRESH_MINUTES * 60))
        except asyncio.TimeoutError:
            continue
