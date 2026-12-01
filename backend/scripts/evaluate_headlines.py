"""Offline evaluation of the headline matcher.

  python -m scripts.evaluate_headlines --build      # live: snapshot real feed headlines + build cases
  python -m scripts.evaluate_headlines              # offline: evaluate the matcher on the snapshot

The snapshot (tests/fixtures/eval_headlines.json) holds REAL headlines from the trusted outlets' public
feeds. Test cases are derived from them mechanically:
  exact / truncated   the real headline (or its first 8 words)             -> must be approved
  altered_*           the headline with one detail changed (number,
                      person, outcome, negation removed, date shifted)    -> must NEVER be approved
  fact_check          a fact-checker's rated-false headline restated       -> must NEVER be approved
  unrelated           invented claims about other topics                   -> must NEVER be approved
"Approved" means kind in exact/near/paraphrase/old. The key safety metric is false approvals (target 0).
"""
import argparse
import asyncio
import json
import random
import re
import tempfile
from datetime import date
from pathlib import Path

from db.headlines import HeadlineIndex
from services import headline_match as hm
from services.feeds import is_excluded_section, strip_fact_check_markers
from services.text_compare import content_tokens

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "eval_headlines.json"
UNRELATED_SOURCE = REPO_ROOT / "tests" / "fixtures" / "eval_synthetic.jsonl"
APPROVED = {"exact", "near", "paraphrase", "old"}

_OUTCOME_SWAPS = {
    "approves": "rejects", "approved": "rejected", "rejects": "approves", "rejected": "approved",
    "signs": "vetoes", "signed": "vetoed", "opens": "closes", "opened": "closed", "wins": "loses", "won": "lost",
    "arrested": "released", "arrests": "releases", "released": "arrested", "convicted": "acquitted",
    "acquitted": "convicted", "raises": "lowers", "lowers": "raises", "increase": "decrease", "decrease": "increase",
}
_PERSON_SWAPS = [
    (r"\bSara Duterte\b", "Rodrigo Duterte"), (r"\bVP Sara\b", "Digong Duterte"),
    (r"\bRodrigo Duterte\b", "Sara Duterte"), (r"\bBam Aquino\b", "Imee Marcos"),
]
_NEGATION_RE = re.compile(r"\b(?:not|no|never|hindi|walang)\b\s*", re.IGNORECASE)
_NUMBER_TOKEN_RE = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)(?![\w])")
_DAY_BEFORE_MONTH_RE = re.compile(r"^\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)", re.IGNORECASE)
_DATE_TOKEN_RE = re.compile(r"\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+)(\d{1,2})\b")


def _shift_number(title: str) -> str | None:
    for match in _NUMBER_TOKEN_RE.finditer(title):
        raw = match.group(1)
        value = raw.replace(",", "")
        if not value.replace(".", "").isdigit() or (len(value) == 4 and 1900 <= int(float(value)) <= 2099):
            continue
        if _DATE_TOKEN_RE.search(title[max(0, match.start() - 14):match.end()]) or _DAY_BEFORE_MONTH_RE.search(title[match.start():match.end() + 14]):
            continue
        changed = str(int(float(value)) + 7) if "." not in value else str(round(float(value) + 7, 1))
        return title[:match.start()] + changed + title[match.end():]
    return None


def _swap_outcome(title: str) -> str | None:
    for word, opposite in _OUTCOME_SWAPS.items():
        pattern = re.compile(rf"\b{word}\b", re.IGNORECASE)
        if pattern.search(title):
            return pattern.sub(opposite, title, count=1)
    return None


def _swap_person(title: str) -> str | None:
    for pattern, replacement in _PERSON_SWAPS:
        if re.search(pattern, title):
            return re.sub(pattern, replacement, title, count=1)
    return None


def _drop_negation(title: str) -> str | None:
    if _NEGATION_RE.search(title):
        changed = " ".join(_NEGATION_RE.sub("", title, count=1).split())
        return changed if len(changed.split()) >= 5 else None
    return None


def _shift_date(title: str) -> str | None:
    match = _DATE_TOKEN_RE.search(title)
    if not match:
        return None
    day = int(match.group(2))
    return title[:match.start(2)] + str((day % 27) + 2) + title[match.end(2):]


def build_cases(rows: list[dict], seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    usable = [r for r in rows if not is_excluded_section(r.get("section", "")) and not r.get("is_fact_check")
              and len(content_tokens(r["title"])) >= 5 and len(r["title"].split()) >= 6]
    rng.shuffle(usable)
    cases: list[dict] = []

    def add(kind, row, claim, expect):
        if claim and claim.strip() and claim != row["title"] or kind in {"exact"}:
            cases.append({"id": f"{kind}-{len(cases):03d}", "kind": kind, "expect": expect, "claim": claim,
                          "source_url": row["url"]})

    for row in usable[:60]:
        add("exact", row, row["title"], "approved")
    truncated = 0
    for row in usable[60:]:
        words = row["title"].split()
        cut = " ".join(words[:8])
        if len(words) >= 10 and len(content_tokens(cut)) >= 5:  # a half-copied headline that still says something
            add("truncated", row, cut, "approved")
            truncated += 1
        if truncated >= 30:
            break
    for name, fn in (("altered_number", _shift_number), ("altered_outcome", _swap_outcome),
                     ("altered_person", _swap_person), ("altered_negation", _drop_negation),
                     ("altered_date", _shift_date)):
        count = 0
        for row in usable:
            changed = fn(row["title"])
            if changed and changed != row["title"]:
                add(name, row, changed, "not_approved")
                count += 1
            if count >= 20:
                break
    for row in [r for r in rows if r.get("is_fact_check") and r.get("fc_rating") == "false"][:20]:
        claim = strip_fact_check_markers(row["title"])
        if len(content_tokens(claim)) >= 3:
            cases.append({"id": f"fact_check-{len(cases):03d}", "kind": "fact_check", "expect": "not_approved",
                          "claim": claim, "source_url": row["url"]})
    if UNRELATED_SOURCE.exists():
        for line in UNRELATED_SOURCE.read_text(encoding="utf-8").splitlines()[:25]:
            if line.strip():
                item = json.loads(line)
                if item.get("expected_verifiable"):
                    cases.append({"id": f"unrelated-{len(cases):03d}", "kind": "unrelated", "expect": "not_approved",
                                  "claim": item["claim"], "source_url": ""})
    return cases


async def evaluate(rows: list[dict], cases: list[dict], today: date) -> dict:
    from config import settings

    # Offline by construction: no live search fallback and no model judge.
    saved = (settings.SEARCH_API_KEY, settings.GEMINI_API_KEY)
    settings.SEARCH_API_KEY = settings.GEMINI_API_KEY = None
    try:
        return await _evaluate(rows, cases, today)
    finally:
        settings.SEARCH_API_KEY, settings.GEMINI_API_KEY = saved


async def _evaluate(rows: list[dict], cases: list[dict], today: date) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        index = HeadlineIndex(Path(tmp) / "eval.sqlite3")
        index.upsert(rows)
        results = []
        for case in cases:
            decision = await hm.match_claim(case["claim"], index=index, today=today)
            approved = decision.decisive and decision.kind in APPROVED
            results.append({**case, "decision": decision.kind, "decisive": decision.decisive, "approved": approved,
                            "warnings": decision.warnings,
                            "matched_url": decision.best.url if decision.best else None})
    by_kind: dict[str, dict] = {}
    for r in results:
        stats = by_kind.setdefault(r["kind"], {"cases": 0, "approved": 0, "altered": 0, "fact_check": 0, "none": 0})
        stats["cases"] += 1
        stats["approved"] += int(r["approved"])
        key = r["decision"] if r["decision"] in {"altered", "fact_check"} else ("none" if not r["decisive"] else "other")
        stats[key] = stats.get(key, 0) + 1
    must_not = [r for r in results if r["expect"] == "not_approved"]
    # High-stakes claims (deaths, arrests, disasters) deliberately need two outlets, so they are reported apart.
    held_high_stakes = [r for r in results if r["expect"] == "approved" and not r["approved"] and "high_stakes_single_outlet" in r["warnings"]]
    must = [r for r in results if r["expect"] == "approved" and r not in held_high_stakes]
    return {
        "snapshot_rows": len(rows), "cases": len(results), "by_kind": by_kind,
        "false_approvals": sum(r["approved"] for r in must_not),
        "false_approval_cases": [r for r in must_not if r["approved"]][:20],
        "approved_recall": round(sum(r["approved"] for r in must) / max(1, len(must)), 4),
        "held_back_high_stakes": len(held_high_stakes),
        "missed_approvals": [r for r in must if not r["approved"]][:20],
        "altered_detected": sum(1 for r in results if r["kind"].startswith("altered") and r["decision"] == "altered"),
        "altered_total": sum(1 for r in results if r["kind"].startswith("altered")),
    }


def snapshot_rows(path: Path = FIXTURE) -> tuple[list[dict], date]:
    from services.feeds import detect_fact_check

    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["rows"]
    for row in rows:  # recompute so the current rating rules are what gets evaluated
        row["is_fact_check"], row["fc_rating"] = detect_fact_check(row["title"], row["source_tier"], row.get("summary", ""))
    return rows, date.fromisoformat(data["today"])


async def build_snapshot() -> None:
    import httpx

    from services.feeds import USER_AGENT, fetch_feed, load_feeds
    from config import settings

    rows: dict[str, dict] = {}
    async with httpx.AsyncClient(timeout=settings.FEED_TIMEOUT_SECONDS, follow_redirects=True,
                                 headers={"User-Agent": USER_AGENT}) as client:
        for feed in load_feeds():
            try:
                for item in await fetch_feed(client, feed):
                    item["summary"] = ""  # headlines only: article text is not redistributed in the fixture
                    rows[item["canonical_url"]] = item
            except Exception as exc:
                print(f"skipped {feed['url']}: {type(exc).__name__}")
    ordered = sorted(rows.values(), key=lambda r: (r["published_at"] or "", r["url"]), reverse=True)
    newest = max((r["published_at"] for r in ordered if r["published_at"]), default=date.today().isoformat())
    FIXTURE.write_text(json.dumps({"today": newest, "rows": ordered}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Wrote {len(ordered)} real headlines to {FIXTURE} (as of {newest}).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", action="store_true", help="download feeds and rewrite the snapshot (live)")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.build:
        asyncio.run(build_snapshot())
        raise SystemExit(0)
    rows, today = snapshot_rows()
    report = asyncio.run(evaluate(rows, build_cases(rows), today))
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text)
