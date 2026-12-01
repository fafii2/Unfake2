"""Local Philippine cities, municipalities, and provinces gazetteer (PSA PSGC)."""
from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from config import BASE_DIR, settings

GAZETTEER_PATH = BASE_DIR / "data" / "ph_gazetteer.json"
INFORMAL_REGIONS_PATH = getattr(settings, "INFORMAL_REGIONS_PATH", BASE_DIR / "data" / "ph_informal_regions.json")

_EXTRA_ALIASES: dict[str, list[str]] = {
    "1380600000": ["Malacañang", "Malacanang"],
    "1381300000": ["QC"],
    "1230800000": ["GenSan", "General Santos", "General Santos City"],
    "1030500000": ["CDO", "Cagayan de Oro", "Cagayan de Oro City"],
}

_BARANGAY_ONLY_RE = re.compile(
    r"^\s*(?:barangay|brgy\.?|bgy\.?)\s+[^,]+$",
    re.IGNORECASE,
)

_PERSON_PREFIX_RE = re.compile(
    r"(?:^|\b)(?:si|ni|kay|president|pangulong|pres\.?|senator|senador|sen\.?|"
    r"governor|gov\.?|mayor|secretary|kalihim|sec\.?|vice\s+president|vp)\s+$",
    re.IGNORECASE,
)
_LOCATIVE_PREFIX_RE = re.compile(r"(?:^|\b)(?:sa|in|at|from|across|near)\s+$", re.IGNORECASE)
_WELL_KNOWN_SINGLE_CITIES = {"manila", "makati", "pasig", "bacoor", "malolos", "malacanang", "gensan", "cdo", "qc", "ncr"}


def _norm(text: str) -> str:
    folded = unicodedata.normalize("NFKD", str(text or ""))
    ascii_text = "".join(ch for ch in folded if not unicodedata.combining(ch))
    clean = re.sub(r"[^\w\s]", " ", ascii_text.casefold())
    return " ".join(clean.split())


@lru_cache(maxsize=1)
def _load_index() -> dict:
    data = json.loads(GAZETTEER_PATH.read_text(encoding="utf-8"))
    regions = data.get("regions", [])
    provinces = data.get("provinces", [])
    cities_muns = data.get("cities_municipalities", [])
    ambiguous = set(data.get("ambiguous_bare_names", []))

    by_code: dict[str, dict] = {}
    alias_to_entries: dict[str, list[dict]] = {}
    all_aliases: list[tuple[str, str]] = []

    def register(entry: dict):
        by_code[entry["code"]] = entry
        aliases = list(entry.get("aliases", []))
        aliases.extend(_EXTRA_ALIASES.get(entry["code"], []))
        for alias in aliases:
            key = _norm(alias)
            if not key:
                continue
            bucket = alias_to_entries.setdefault(key, [])
            if all(existing["code"] != entry["code"] for existing in bucket):
                bucket.append(entry)
            all_aliases.append((alias, key))

    country = {
        "code": "PH",
        "name": "Philippines",
        "level": "country",
        "region_code": "",
        "aliases": ["Philippines", "Pilipinas", "Republika ng Pilipinas"],
    }
    register(country)
    for reg in regions:
        register(reg)
    for prov in provinces:
        register(prov)
    for cm in cities_muns:
        register(cm)

    # Sort distinct aliases + ASCII-folded variants longest-first with precomputed norm keys
    variant_set: set[str] = set()
    for a, _ in all_aliases:
        if len(a) < 3:
            continue
        variant_set.add(a)
        folded = "".join(
            ch for ch in unicodedata.normalize("NFKD", a) if not unicodedata.combining(ch)
        )
        if len(folded) >= 3:
            variant_set.add(folded)
    alias_variants: list[tuple[str, str]] = []
    for variant in sorted(variant_set, key=len, reverse=True):
        vkey = _norm(variant)
        if vkey:
            alias_variants.append((variant, vkey))
    return {
        "metadata": data.get("metadata", {}),
        "by_code": by_code,
        "alias_to_entries": alias_to_entries,
        "ambiguous": ambiguous,
        "alias_variants": alias_variants,
    }


def resolve_place(place_text: str) -> dict:
    """Resolve a Philippine place mention to a canonical PSGC entry or ambiguous/unknown."""
    raw = str(place_text or "").strip()
    if not raw or _BARANGAY_ONLY_RE.match(raw):
        return {"status": "unknown", "raw": place_text}
    key = _norm(raw)
    if not key or key == "unknown":
        return {"status": "unknown", "raw": place_text}

    idx = _load_index()
    entries = idx["alias_to_entries"].get(key)

    if entries:
        if key in idx["ambiguous"] and not any(
            e.get("level") in {"province", "region", "country"} for e in entries
        ):
            return {
                "status": "ambiguous",
                "raw": place_text,
                "candidates": [
                    f"{e['name']}, {e.get('parent_province_name', '')}".strip(", ")
                    for e in entries[:5]
                ],
            }
        if len(entries) == 1:
            return {"status": "resolved", "raw": place_text, **entries[0]}
        # Disambiguate if both a city/province share exact alias (prefer province when bare, city when "city")
        if "city" in key:
            cities = [e for e in entries if e.get("level") == "city_mun" and e.get("type") == "City"]
            if len(cities) == 1:
                return {"status": "resolved", "raw": place_text, **cities[0]}
        provs = [e for e in entries if e.get("level") == "province"]
        if len(provs) == 1 and "city" not in key:
            return {"status": "resolved", "raw": place_text, **provs[0]}
        return {
            "status": "ambiguous",
            "raw": place_text,
            "candidates": [e["name"] for e in entries[:5]],
        }

    # Check if bare municipality name without province matches ambiguous list (e.g. "San Jose City" vs "San Jose")
    bare_key = _norm(re.sub(r"\b(?:city|municipality|province)\b", "", key))
    if bare_key in idx["ambiguous"]:
        cand_entries = idx["alias_to_entries"].get(bare_key, [])
        return {
            "status": "ambiguous",
            "raw": place_text,
            "candidates": [
                f"{e['name']}, {e.get('parent_province_name', '')}".strip(", ")
                for e in cand_entries[:5]
            ],
        }

    # Substring fallback inside longer phrases (e.g. "Dagupan, Pangasinan" -> longest matching alias)
    best_match = None
    best_len = 0
    padded_key = f" {key} "
    for _, akey in idx["alias_variants"]:
        if len(akey) <= best_len:
            continue
        if f" {akey} " not in padded_key:
            continue
        cands = idx["alias_to_entries"].get(akey, [])
        if len(cands) == 1 and akey not in idx["ambiguous"]:
            best_match = cands[0]
            best_len = len(akey)
    if best_match:
        return {"status": "resolved", "raw": place_text, **best_match}

    return {"status": "unknown", "raw": place_text}


@lru_cache(maxsize=1)
def _load_informal_regions() -> dict:
    if not INFORMAL_REGIONS_PATH.exists():
        return {"by_alias": {}, "regions": {}}
    data = json.loads(INFORMAL_REGIONS_PATH.read_text(encoding="utf-8"))
    regions = data.get("regions") or {}
    by_alias: dict[str, dict] = {}
    for key, info in regions.items():
        entry = {
            "key": _norm(key),
            "name": str(info.get("name") or key),
            "approximate": bool(info.get("approximate", True)),
            "contains": {_norm(c) for c in (info.get("contains") or []) if _norm(c)},
            "parent_regions": {_norm(p) for p in (info.get("parent_regions") or []) if _norm(p)},
            "aliases": [str(a) for a in (info.get("aliases") or [key])],
        }
        for alias in entry["aliases"]:
            akey = _norm(alias)
            if akey:
                by_alias[akey] = entry
    return {"by_alias": by_alias, "regions": regions}


def resolve_informal_region(place_text: str) -> dict | None:
    """Resolve an informal PH region or island name (approximate, containment-only)."""
    key = _norm(place_text)
    if not key:
        return None
    idx = _load_informal_regions()
    if key in idx["by_alias"]:
        return idx["by_alias"][key]
    return None


def extract_place_from_text(text: str) -> tuple[str, str]:
    """Extract the most specific verbatim place span from article text."""
    if not text:
        return "unknown", ""
    idx = _load_index()
    padded_norm = f" {_norm(text)} "
    # Check longest known aliases first (e.g. "Bacoor, Cavite" or "Iloilo City" before "Cavite" / "Philippines")
    best_span = ""
    best_priority: tuple[int, int, int] = (-1, -1, -1)
    level_rank = {"city_mun": 3, "province": 2, "region": 1, "country": 0}

    for alias, akey in idx["alias_variants"]:
        if f" {akey} " not in padded_norm:
            continue
        for m in re.finditer(rf"(?<!\w){re.escape(alias)}(?!\w)", text, re.IGNORECASE):
            span = m.group(0)
            prefix = text[max(0, m.start() - 24):m.start()]
            if _PERSON_PREFIX_RE.search(prefix):
                continue
            resolved = resolve_place(span)
            in_lead = 1 if m.start() < 350 else 0
            if resolved["status"] == "resolved":
                level = resolved.get("level", "")
                if level == "city_mun" and " " not in span.strip() and _norm(span) not in _WELL_KNOWN_SINGLE_CITIES:
                    if not _LOCATIVE_PREFIX_RE.search(prefix):
                        continue
                prio = (in_lead, level_rank.get(level, 0), len(span))
            elif resolved["status"] == "ambiguous":
                if " " not in span.strip() and not _LOCATIVE_PREFIX_RE.search(prefix):
                    continue
                prio = (in_lead, 0, len(span))
            else:
                continue
            if prio > best_priority:
                best_priority = prio
                best_span = span

    if best_span:
        return best_span, best_span

    # Fallback: check curated informal Philippine regions (only when no PSGC place matched)
    inf = _load_informal_regions()
    for akey, entry in sorted(inf["by_alias"].items(), key=lambda kv: len(kv[0]), reverse=True):
        if f" {akey} " not in padded_norm:
            continue
        for alias in entry["aliases"]:
            m = re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", text, re.IGNORECASE)
            if m:
                span = m.group(0)
                return span, span
    return "unknown", ""


def compare_places(claim_where: str, article_where: str) -> dict:
    """Compare claim and article places using PSGC codes and administrative hierarchy."""
    c = resolve_place(claim_where)
    a = resolve_place(article_where)
    if c["status"] != "resolved" or a["status"] != "resolved":
        return {"status": "unknown", "claim": c, "article": a}

    if c["code"] == a["code"]:
        return {"status": "match", "claim": c, "article": a}

    # Hierarchy check: broader vs narrower
    def is_broader(broad: dict, narrow: dict) -> bool:
        if broad["level"] == "country" and narrow["level"] != "country":
            return True
        if broad["level"] == "region" and narrow.get("region_code") == broad["code"]:
            return True
        if (
            broad["level"] == "province"
            and narrow["level"] == "city_mun"
            and narrow.get("parent_province_code") == broad["code"]
        ):
            return True
        return False

    if is_broader(c, a):
        # Article reports a place inside the claim's broader area (claim "Cavite", article "Bacoor").
        return {"status": "match", "relation": "narrower", "claim": c, "article": a}
    if is_broader(a, c):
        return {"status": "contained", "claim": c, "article": a}

    return {"status": "mismatch", "claim": c, "article": a}


def _split_compound_places(claim_where: str) -> list[str]:
    """Split multi-place lists like 'Tacurong City and Cotabato City' without splitting 'City, Province'."""
    raw = str(claim_where or "").strip()
    if not raw or not re.search(r"\b(?:and|at)\b|;", raw, re.IGNORECASE):
        return []
    parts = [p.strip() for p in re.split(r"\s*(?:,|;|\band\b|\bat\b)\s*", raw) if p.strip()]
    resolved_parts: list[tuple[str, dict]] = []
    for p in parts:
        rp = resolve_place(p)
        if rp.get("status") == "resolved":
            resolved_parts.append((p, rp))
        elif resolve_informal_region(p):
            resolved_parts.append((p, {"status": "informal"}))
    if len(resolved_parts) < 2:
        return []
    codes = {rp.get("code") for _, rp in resolved_parts if rp.get("code")}
    if len(codes) < 2 and not any(rp.get("status") == "informal" for _, rp in resolved_parts):
        return []
    return [p for p, _ in resolved_parts]


def compare_places_with_fallback(
    claim_where: str,
    article_where: str,
    article_text: str = "",
) -> dict:
    """Compare places strictly via PSGC first; handle compound multi-place claims and informal-region/verbatim fallback."""
    compound = _split_compound_places(claim_where)
    if compound:
        lead_text = str(article_text or "")[:600]
        part_results: list[str] = []
        for sub_place in compound:
            # Check sub_place against article_where first, then verbatim in lead paragraph if resolved in PSGC
            sub_cmp = compare_places_with_fallback(sub_place, article_where, article_text=article_text)
            if sub_cmp["status"] == "match":
                part_results.append("match")
            elif lead_text and re.search(rf"(?<!\w){re.escape(_norm(sub_place))}(?!\w)", _norm(lead_text)):
                part_results.append("match")
            elif sub_cmp["status"] == "contained":
                part_results.append("contained")
            elif sub_cmp["status"] == "mismatch":
                part_results.append("mismatch")
            else:
                part_results.append("unknown")
        if all(s == "match" for s in part_results):
            return {"status": "match", "claim": resolve_place(claim_where), "article": resolve_place(article_where)}
        if any(s in {"match", "contained"} for s in part_results):
            return {"status": "contained", "claim": resolve_place(claim_where), "article": resolve_place(article_where)}
        if all(s == "mismatch" for s in part_results):
            return {"status": "mismatch", "claim": resolve_place(claim_where), "article": resolve_place(article_where)}
        return {"status": "unknown", "claim": resolve_place(claim_where), "article": resolve_place(article_where)}

    strict = compare_places(claim_where, article_where)
    c = strict["claim"]
    a = strict["article"]
    if c["status"] == "resolved" and a["status"] == "resolved":
        return strict
    # Never apply fallback to ambiguous names (e.g. San Jose, Santa Maria, Naga City)
    if c["status"] == "ambiguous":
        return {"status": "unknown", "claim": c, "article": a}
    # Never override when both claim and article already have strict gazetteer resolution
    if c["status"] == "resolved" and a["status"] == "unknown":
        # Check if article_where is an informal region containing c
        inf_a = resolve_informal_region(article_where)
        if inf_a:
            c_keys = {_norm(c.get("name", "")), _norm(c.get("bare_name", "")), _norm(c.get("parent_province_name", ""))}
            if c_keys & inf_a["contains"]:
                return {"status": "contained", "claim": c, "article": a, "approximate": True}
        return strict

    # Claim place itself is unresolved in PSGC (informal region, island, foreign place like The Hague)
    norm_claim = _norm(claim_where)
    if not norm_claim or norm_claim == "unknown":
        return strict

    norm_art = _norm(article_where) if article_where and str(article_where).lower() != "unknown" else ""
    norm_body = _norm(article_text)

    # Check exact verbatim phrase in article's place span or article text FIRST when claim place
    # is unresolved in PSGC (e.g. "Central Mindanao" or "The Hague" present alongside a city dateline).
    if len(norm_claim) >= 3:
        if norm_art == norm_claim:
            return {"status": "match", "claim": c, "article": a, "fallback": "verbatim"}
        if norm_body and re.search(rf"\b{re.escape(norm_claim)}\b", norm_body):
            return {"status": "match", "claim": c, "article": a, "fallback": "verbatim"}
        if norm_art and re.search(rf"\b{re.escape(norm_claim)}\b", norm_art) and len(norm_art.split()) > len(norm_claim.split()):
            return {"status": "contained", "claim": c, "article": a, "fallback": "verbatim"}

    inf_c = resolve_informal_region(claim_where)
    inf_a = resolve_informal_region(article_where)
    if inf_c and a["status"] == "resolved":
        a_keys = {_norm(a.get("name", "")), _norm(a.get("bare_name", "")), _norm(a.get("parent_province_name", ""))}
        if a_keys & inf_c["contains"]:
            # Article place lies inside the claim's informal region (claim broader) -> counts as a match.
            return {"status": "match", "relation": "narrower", "claim": c, "article": a, "approximate": True}
    if inf_c and inf_a:
        if inf_c["key"] == inf_a["key"]:
            return {"status": "match", "claim": c, "article": a, "approximate": True}
        if inf_a["key"] in inf_c["contains"] or inf_c["key"] in inf_a["parent_regions"]:
            return {"status": "match", "relation": "narrower", "claim": c, "article": a, "approximate": True}
        if inf_c["key"] in inf_a["contains"] or inf_a["key"] in inf_c["parent_regions"]:
            return {"status": "contained", "claim": c, "article": a, "approximate": True}
        return {"status": "unknown", "claim": c, "article": a, "approximate": True}

    return {"status": "unknown", "claim": c, "article": a}
