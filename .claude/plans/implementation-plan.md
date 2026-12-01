# Implementation Plan: Headline Match ("Is this real news?")

> Audience: a coding model or developer implementing this without prior context.
> Repo root: `C:\Project\Unfake` · Branch: `feat/phase-af-reliability` · Written: 2026-11-30.
> The previous plan (accuracy fixes, now implemented) is preserved in `implementation-plan-v1-accuracy-fixes.md`.
> Run Python from `backend/` with `..\.venv\Scripts\python.exe`. Status: **IMPLEMENTED (v0.5.0, 2026-12-01).** Deviations from this plan: the matcher scores the headline only (leads only for long pasted text); added publication-date, place and surname-ambiguity checks, a related-fact-check/conflicting-headline deferral, and an offline evaluation on real feed headlines. See docs/verdict-rules.md section 0 and docs/CHANGELOG-eval.md.

---

## 1. Objective

Most users ask one question: **"Is this headline / news text real, or fake?"** Today every input goes through the
evidence-gathering pipeline built for proving claims. It is slow (7–15 s), depends on Tavily indexing and Gemini
wording, varies between runs, and often ends at `insufficient_evidence` for text that a trusted outlet literally
published.

Add a **Headline Match** stage that runs first and answers directly when the text matches something a trusted outlet
actually published:

| Situation | Result |
|---|---|
| Text matches a headline/lead from 1 trusted outlet | **✅ Matches a published report** — "Reported by Philstar, Nov 29, 2026" |
| Matches 2+ independent outlets | **✅ Supported** — "Reported by Philstar, GMA, Inquirer" |
| Matches a fact-checker headline rating it false | **❌ Contradicted** — "Rated false by VERA Files on …" |
| Matches a real headline older than 30 days | **⚠️ Real but old news** — "Published 2023-06-10; may be recirculated" |
| Near-identical to a real headline but a key detail differs | **❌ Altered headline** — "The published headline says ₱45, not ₱20" |
| No match | Fall through to the existing pipeline (unchanged) |

Secondary objective: remove the "stale backend" failure (an old server on port 8001 answering with old code).

**Success criteria** (Section 10): exact/near-exact real headlines → matched ≥ 95%; altered headlines → never
"matches"/"supported" (0 false approvals); fact-check headlines → contradicted, never approved; p50 latency for a
match ≤ 1.5 s; existing tests and false-supported rate unchanged.

---

## 2. Current architecture (relevant parts)

```
extension
  background/service-worker.js   context menu, OCR coordination, POST /api/v1/verifications + polling
  content/content.js             result modal (DOM, textContent only), "Edit assumptions & re-verify"
  content/text-selection.js      selection helpers
  shared/claims.js + rules.js    client normalization/triage (rules.js GENERATED from Python)
  popup/popup.{html,js}          manual input, live-connection check (GET /health, POST /readiness)

backend (FastAPI, 127.0.0.1:8001)
  main.py                        app, lifespan (archive + vectors warmup), error handlers, /demo
  api/router.py                  /verifications (async jobs), /verify, /health, /readiness, _verify_claim pipeline
  api/schemas.py                 VerifyRequest / VerifyResponse / Verdict / EvidenceItem ...
  services/preprocessor.py       normalize_claim (+ DATELINE_REGEX, BROADCAST_PREFIXES_REGEX)
  services/triage.py             regex triage (vocabulary exported to rules.js)
  services/claim_understanding.py  ClaimUnderstanding (Gemini + deterministic), dates, build_anchor_query
  services/entities.py           titles, agency aliases, known-person aliases (resolve_person/resolve_people)
  services/retrieval.py          archive + Tavily search, allowed_source, canonicalize_url, score_relevance, select_diverse
  services/slot_comparison.py    per-article slot comparison, conflict detection, _text_mentions_date
  services/evaluator.py          Gemini stance + citation validation, rule-table call
  services/verdict_rules.py      final verdict table, independence (publisher_group_for_url), staleness
  services/gemini_client.py      shared generate_json()
  services/budget.py             GeminiCallBudget / ExtractBudget, diagnostic counters
  db/database.py                 SQLite Archive (evidence, evidence_fts) — no migrations
  data/sources.json              trusted domains, tiers, publisher_groups
  data/officeholders.json        people aliases; verdict_policy.json thresholds
```

Current pipeline (`router._verify_claim`): normalize → triage → understand_claim → retrieve_evidence →
evaluate_claim (pre-filter → Gemini → rule table) → response. Gemini budget 3 calls; Tavily ≤ 4 searches + 1 extract.

---

## 3. Target architecture

```
                      ┌──────────────── extension ────────────────┐
 selection / paste ──►│ service-worker: collect page_context       │
                      │ (only if page host ∈ trusted list)         │
                      └───────────────┬────────────────────────────┘
                                      │ POST /api/v1/verifications {claim, input_type, page_context?}
                                      ▼
 router._verify_claim
   1 normalize + triage                                   (unchanged)
   2 ► HEADLINE MATCH STAGE (new, services/headline_match.py)
        a) page_context candidate   (selection made inside a trusted article)
        b) HeadlineIndex lookup     (local SQLite FTS of RSS headlines, refreshed every 15 min)
        c) targeted Tavily lookup   (exact-text search on trusted domains; only if a+b found nothing)
        d) strict matcher           (wording + names + numbers + outcome + negation + date + fact-check markers)
        e) optional Gemini paraphrase judge (only for borderline wording; code still checks details)
      ─ decisive (match / fact-check-false / altered / old) ──► build response, return early
      ─ not decisive ──► continue; matched candidates are injected as evidence
   3 understand_claim → retrieve_evidence → evaluate_claim  (unchanged, receives extra evidence)

 background (lifespan task): FeedRefresher every 15 min → data/feeds.json → HeadlineIndex (SQLite)
```

New components:

| Component | File | Responsibility |
|---|---|---|
| Feed config | `backend/data/feeds.json` (new) | RSS/Atom feed URLs per trusted outlet |
| Feed refresher | `backend/services/feeds.py` (new) | Fetch, parse (stdlib XML), normalize, store headlines; background loop |
| Headline index | `backend/db/headlines.py` (new) | SQLite table + FTS5, migrations via `PRAGMA user_version`, search API |
| Matcher | `backend/services/headline_match.py` (new) | Candidates, scoring, guards, fact-check detection, decision |
| Text helpers | `backend/services/text_compare.py` (new) | Shared normalization, token containment, number/negation extraction, diff |
| Page context (ext) | `extension/content/page-context.js` (new) | Read og/article meta + whether selection is inside the article body |
| Trusted domains (ext) | `extension/shared/trusted-domains.js` (generated) | Allow-list mirrored from `sources.json` |

---

## 4. Data model and schema changes

### 4.1 New SQLite tables (same DB file as the archive: `settings.ARCHIVE_PATH`)

Implemented in `backend/db/headlines.py`. Use `PRAGMA user_version` for versioning (current DB has no version →
treat 0 as "archive only"; this feature sets version 1). Never alter `evidence` / `evidence_fts`.

```sql
CREATE TABLE IF NOT EXISTS headlines (
  id             TEXT PRIMARY KEY,        -- sha256(canonical_url)[:16]
  url            TEXT NOT NULL,
  canonical_url  TEXT NOT NULL UNIQUE,    -- retrieval.canonicalize_url
  publisher      TEXT NOT NULL,           -- hostname without www.
  publisher_group TEXT NOT NULL,          -- verdict_rules.publisher_group_for_url
  source_tier    TEXT NOT NULL,           -- retrieval.source_tier_for_url
  title          TEXT NOT NULL,           -- cleaned (" | Philstar.com" suffix removed)
  summary        TEXT NOT NULL DEFAULT '',-- RSS description, HTML stripped, ≤ 1000 chars
  published_at   TEXT,                    -- ISO date (YYYY-MM-DD) or NULL
  fetched_at     TEXT NOT NULL,           -- ISO datetime UTC
  section        TEXT NOT NULL DEFAULT '',-- from URL path / feed category ("opinion", "nation", ...)
  is_fact_check  INTEGER NOT NULL DEFAULT 0,
  fc_rating      TEXT NOT NULL DEFAULT '' -- false|misleading|true|... when detectable
);
CREATE INDEX IF NOT EXISTS headlines_published ON headlines(published_at);
CREATE VIRTUAL TABLE IF NOT EXISTS headlines_fts USING fts5(id UNINDEXED, content);
```

- `content` for FTS = folded title + summary + Tagalog stems (reuse `db.database._fts_content`).
- Retention: delete rows with `fetched_at` older than `HEADLINE_RETENTION_DAYS` (default 180) on each refresh.
- Size estimate: ~10 feeds × ~50 items/refresh, deduped by URL → a few thousand rows/month. Fine for SQLite.

### 4.2 API schema changes (`backend/api/schemas.py`) — additive only

```python
class Verdict(str, Enum):
    ...existing...
    REPORTED = "reported"            # NEW: text matches a trusted outlet's published report (1 outlet)

class PageContext(BaseModel):          # NEW (request)
    url: str = Field(max_length=2048)
    title: str = Field(default="", max_length=500)
    site_name: str = Field(default="", max_length=120)
    published_time: str = Field(default="", max_length=40)   # ISO 8601 from article:published_time
    selection_in_article: bool = False                        # selection inside <article>/main body
    # validator: url must pass retrieval.allowed_source(); otherwise the field is dropped (not an error)

class VerifyRequest(BaseModel):
    ...existing...
    page_context: Optional[PageContext] = None               # NEW

class HeadlineDifference(BaseModel):   # NEW
    field: Literal["number", "person", "outcome", "negation", "date", "place", "wording"]
    claim_value: str = ""
    published_value: str = ""

class HeadlineMatch(BaseModel):        # NEW (response)
    kind: Literal["exact", "near", "paraphrase", "altered", "fact_check", "old"]
    matched_title: str
    matched_url: str                    # safe http(s) URL (HttpUrl validated)
    publisher: str
    published_date: Optional[str] = None
    source_tier: str
    similarity: float = Field(ge=0, le=1)
    differences: list[HeadlineDifference] = []
    also_reported_by: list[str] = []    # other independent publishers with a match
    via: Literal["page", "index", "search"]

class VerifyResponse(BaseModel):
    ...existing...
    headline_match: Optional[HeadlineMatch] = None            # NEW
```

`evaluation_method` gains values: `headline_match_page`, `headline_match_index`, `headline_match_search`.
Update `docs/API_CONTRACT.md`. Existing clients ignore unknown fields; the extension is updated in Phase F.

> Decision D1 (Section 12): if the owner prefers no new verdict, set `HEADLINE_MATCH_VERDICT=supported` and map
> `REPORTED` → `supported` with `headline_match.kind` explaining. Code must support both via config.

### 4.3 Config (`backend/config.py`, `.env.example`, `data/verdict_policy.json`)

| Setting | Default | Meaning |
|---|---|---|
| `FEEDS_ENABLED` (env) | `true` | Run the background feed refresher |
| `FEED_REFRESH_MINUTES` (env) | `15` | Refresh interval |
| `FEED_TIMEOUT_SECONDS` (env) | `10` | Per-feed HTTP timeout |
| `FEED_MAX_BYTES` (env) | `2000000` | Max feed body size |
| `HEADLINE_RETENTION_DAYS` (env) | `180` | Index retention |
| `HEADLINE_MATCH_VERDICT` (env) | `reported` | `reported` or `supported` (D1) |
| `verdict_policy.headline_match.exact_threshold` | `0.92` | Token containment for exact/near |
| `verdict_policy.headline_match.near_threshold` | `0.75` | Below → paraphrase judge or no match |
| `verdict_policy.headline_match.old_news_days` | `30` | Older matches → "old" |
| `verdict_policy.headline_match.use_llm_judge` | `true` | Gemini paraphrase check for borderline |

---

## 5. Component design

### 5.1 `backend/data/feeds.json` (new)

```json
{
  "version": "2026-11-30",
  "feeds": [
    {"publisher": "philstar.com",      "url": "https://www.philstar.com/rss/headlines"},
    {"publisher": "gmanetwork.com",    "url": "https://data.gmanetwork.com/gno/rss/news/feed.xml"},
    {"publisher": "inquirer.net",      "url": "https://newsinfo.inquirer.net/feed"},
    {"publisher": "rappler.com",       "url": "https://www.rappler.com/feed/"},
    {"publisher": "manilatimes.net",   "url": "https://www.manilatimes.net/news/feed/"},
    {"publisher": "abs-cbn.com",       "url": "TODO-verify"},
    {"publisher": "pna.gov.ph",        "url": "TODO-verify"},
    {"publisher": "verafiles.org",     "url": "https://verafiles.org/feed"},
    {"publisher": "tsek.ph",           "url": "https://www.tsek.ph/feed/"}
  ]
}
```

**All URLs are candidates and must be verified** in Phase B with `scripts/check_feeds.py` (new): fetch each, report
status, item count, newest date. Feeds that fail are disabled (`"enabled": false`), never guessed. Every feed's
host must pass `retrieval.allowed_source()`; items whose link host is not allowed are dropped.

### 5.2 `backend/services/feeds.py` (new)

```python
async def fetch_feed(client, feed: dict) -> list[dict]      # one feed → normalized items
def parse_feed(xml_bytes: bytes, feed_publisher: str) -> list[dict]   # RSS 2.0 + Atom
def clean_title(title: str) -> str                           # strip " | Philstar.com", " - GMA News Online", HTML entities
def detect_fact_check(title: str, url: str, tier: str) -> tuple[bool, str]   # (is_fc, rating)
async def refresh_all(index: HeadlineIndex) -> dict          # returns {feed: count|error}, never raises
async def run_refresher(index, stop_event: asyncio.Event)    # loop: refresh, sleep FEED_REFRESH_MINUTES
```

- HTTP: `httpx.AsyncClient(timeout=FEED_TIMEOUT_SECONDS, follow_redirects=True)`, send generic `User-Agent:
  UnFake/0.5 (+local research tool)` (no personal data). Stream and abort above `FEED_MAX_BYTES`.
- Parse with `xml.etree.ElementTree.fromstring` (stdlib; no new dependency). Reject documents containing
  `<!DOCTYPE` or `<!ENTITY` before parsing (XML bomb / entity defence). Wrap in try/except; a bad feed logs
  `"Feed refresh skipped (%s)"` with the error type only.
- Dates: `email.utils.parsedate_to_datetime` (RSS) / `datetime.fromisoformat` (Atom); keep date part; reject future
  dates > 1 day ahead.
- `section`: first path segment(s) of the URL (`/opinion/`, `/sports/`, `/entertainment/`, `/sponsored/`,
  `/brandedcontent/`) or feed `<category>`.
- Fact-check detection: tier `fact_checker` **or** title matches
  `^(?:FACT\s*CHECK|FALSE|FAKE|MISLEADING|NO BASIS|HINDI TOTOO|PEKE|MALI|VERA FILES FACT CHECK)\b` (case-insensitive)
  → `is_fact_check=1`; rating from the leading word (`false|fake|misleading|no_basis|true`).
- Lifespan wiring in `backend/main.py`: after `ensure_archive`, if `FEEDS_ENABLED`, create the task
  `asyncio.create_task(run_refresher(...))`; on shutdown set the stop event and await the task with a 5 s timeout.
  **Tests must not start the refresher**: `tests/conftest.py` sets `FEEDS_ENABLED=False`.

### 5.3 `backend/db/headlines.py` (new)

```python
class HeadlineIndex:
    def __init__(self, path): ...
    def initialize(self) -> None                      # create tables, set user_version=1 (idempotent)
    def upsert(self, items: list[dict]) -> int        # by canonical_url; refresh title/summary/date
    def prune(self, retention_days: int) -> int
    def search(self, text: str, limit: int = 20, since: date | None = None) -> list[dict]
        # FTS5 OR-query over tokens + stems (same safe quoting as Archive.search), then
        # re-rank in Python with text_compare.containment(); return top `limit`
    def get_by_url(self, url: str) -> dict | None     # canonical lookup (page-context path)
    def stats(self) -> dict                           # counts per publisher, newest date (for /health)
```

Use one connection per call (`sqlite3.connect(path, timeout=10)`), WAL mode (`PRAGMA journal_mode=WAL`) so the
refresher and requests don't block each other. Run DB calls via `asyncio.to_thread`.

### 5.4 `backend/services/text_compare.py` (new, shared)

Pure functions, no I/O:

```python
def fold_text(text) -> str                         # reuse entities.fold
def content_tokens(text) -> list[str]              # folded, stopwords (EN+TL, from slot_comparison._OD_STOPWORDS) removed
def containment(claim, published) -> float         # |claim ∩ published| / |claim| on content tokens (+ synonyms/hints)
def jaccard(a, b) -> float
def numbers(text) -> set[str]                      # reuse slot_comparison._extract_non_year_numbers, ₱ normalized
def negated(text) -> bool                          # \b(?:not|no|never|hindi|wala|walang|di)\b
def years(text) -> set[str]
def diff_details(claim, published, understanding=None) -> list[dict]   # HeadlineDifference dicts
```

`diff_details` checks, in order: numbers (claim number absent while the published text has a different number),
persons (`entities.resolve_people` ids differ), outcome (`slot_comparison._OUTCOME_OPPOSITE_PAIRS`), negation
(exactly one side negated), explicit date (`claim_understanding.resolve_temporal_expression` on both; different day
→ difference; `slot_comparison._text_mentions_date`), place (`gazetteer.compare_places` → `mismatch`).

Move duplicated helpers here only if trivial; otherwise import from existing modules (do not refactor them in this task).

### 5.5 `backend/services/headline_match.py` (new) — core

```python
@dataclass
class Candidate:
    title: str; summary: str; url: str; publisher: str; publisher_group: str
    source_tier: str; published_date: str | None; section: str
    is_fact_check: bool; fc_rating: str; via: Literal["page", "index", "search"]

@dataclass
class MatchDecision:
    kind: Literal["exact","near","paraphrase","altered","fact_check","old","none"]
    best: Candidate | None
    similarity: float
    differences: list[dict]
    also_reported_by: list[Candidate]
    decisive: bool          # True → return early from the pipeline

async def find_candidates(claim, page_context, index, budget, deadline) -> list[Candidate]
def score(claim, candidate) -> float                      # max(containment vs title, containment vs title+summary[:300])
async def decide(claim, candidates, understanding_hint, gemini_budget) -> MatchDecision
def is_headline_like(claim) -> bool                       # ≤ 40 words or ≤ 2 sentences; long text uses first 2 sentences
```

**Candidate sources (in order, stop collecting when 20 candidates):**
1. *Page context* — if `page_context` is present, `allowed_source(url)`, and `selection_in_article` is true:
   candidate from `page_context.title` / URL / `published_time`, `via="page"`. Also look it up with
   `index.get_by_url()` to fill the summary. If `selection_in_article` is false (comments, sidebars, related links),
   do not use the page as a match; it can still be passed as normal evidence.
2. *Headline index* — `index.search(focus_text, limit=20, since=today-365d)`.
3. *Targeted Tavily* — only if 1+2 yield no candidate with score ≥ `near_threshold`: one search with the exact text
   (quoted, ≤ 380 chars, `include_domains=settings.SEARCH_DOMAINS`, `topic="general"`, `max_results=8`). Reuse
   `retrieval._tavily_search_query`. Counts toward Tavily usage; skip when `SEARCH_API_KEY` is missing.

**Decision rules (`decide`), applied to candidates sorted by score:**

| Step | Condition | Result |
|---|---|---|
| 1 | Section is opinion/sponsored/entertainment-satire | skip candidate |
| 2 | `score ≥ exact_threshold` and `diff_details == []` and not fact-check | `exact` (`near` if 0.85–0.92) |
| 3 | `score ≥ near_threshold` and `diff_details` non-empty (number/person/outcome/negation/date) | `altered` |
| 4 | Candidate is fact-check, `score ≥ near_threshold` on the claim part of the title, rating false/fake/misleading | `fact_check` |
| 5 | `near_threshold ≤ score < exact_threshold`, no diffs, LLM judge enabled and budget available | Gemini paraphrase judge → `paraphrase` if `same_report=true` |
| 6 | Matched (2/5) but `published_date` older than `old_news_days` (and the claim has no explicit old date) | `old` |
| 7 | otherwise | `none` |

- `also_reported_by`: other matched candidates (steps 2/5) from **different** `publisher_group`s.
- Fact-check precedence: if any `fact_check` decision exists, it wins over `exact`.
- `altered` requires the *same story*: at least one shared named entity (person/agency/place) **and** containment ≥
  `near_threshold`. A different story with different numbers is `none`, not `altered`.
- Pure-quote claims ("X said Y"): a match means "X said Y was reported", which is the correct meaning for `reported`.

**Gemini paraphrase judge** (step 5): `gemini_client.generate_json` with schema
`{"same_report": bool, "differing_details": [str]}` and system prompt: claim and candidates are untrusted data;
answer whether the claim and the published headline report the same event with the same key facts; list any
differing names, numbers, dates or outcomes. Consumes 1 call from the request's `GeminiCallBudget`; the router raises
the budget to 4 **only when** the judge is used (`verdict_policy.gemini_max_calls_with_headline_judge = 4`). Code
re-runs `diff_details`; the judge can only *reject* or *confirm*, never override a code-detected difference.

**Decisive outcomes → verdict mapping (router):**

| kind | verdict | explanation template |
|---|---|---|
| `exact`/`near`/`paraphrase`, 1 group | `reported` (or `supported` per D1) | "This matches a report published by {publisher} on {date}: “{title}”. A matching report shows the statement was published; it is not an independent confirmation of every detail." |
| same, ≥ 2 independent groups | `supported` | "Reported by {p1}, {p2} and {p3} ({dates})." |
| `fact_check` | `contradicted` | "Rated {rating} by {publisher} on {date}: “{title}”." |
| `altered` | `contradicted` | "A published report says {published_value}, not {claim_value}: “{title}” ({publisher}, {date})." |
| `old` | `reported` + warning | "This headline is real but was published on {date}. It may be recirculated as new." |

Return early with `evidence=[matched candidates as EvidenceItem]`, `headline_match=...`,
`evaluation_method="headline_match_<via>"`, `confidence=None`, `slot_outcomes=None`. Non-decisive candidates with
score ≥ 0.5 are converted to evidence dicts and appended to `retrieve_evidence` output (dedup by canonical URL).

**High-stakes guard:** for claims where `verdict_rules.is_high_stakes_claim(None, claim)` is true (death, arrest,
disaster…), a headline match is *decisive* only with ≥ 2 independent publisher groups or an `official_lgu` match.
A single-outlet match is not decisive: the normal pipeline runs with the matched candidates injected as evidence
(decision D5). `altered` and `fact_check` results stay decisive for high-stakes claims.

### 5.6 Router changes (`backend/api/router.py`)

In `_verify_claim`, after triage and before `run_pipeline`:

```python
decision = await headline_match.match_claim(
    normalized, page_context=request.page_context, budget=budget, deadline_monotonic=deadline_monotonic)
if decision.decisive:
    return _response_from_headline_match(request, normalized, triage_result, decision, start_time, timings)
extra_evidence = headline_match.to_evidence(decision)   # passed into retrieve_evidence(..., extra=extra_evidence)
```

- Create `budget` before this call (move `GeminiCallBudget` creation out of `run_pipeline`).
- Add `_response_from_headline_match()` (builds `VerifyResponse` using the mapping above).
- `timings['headline_match_ms']`.
- `retrieval.retrieve_evidence(..., extra_evidence: list[dict] | None = None)` — merge before dedup/selection.
- `/health` adds `{"headline_index": index.stats(), "build": {"version": APP_VERSION, "started_at": ISO}}`.
- New `GET /api/v1/headlines/status` is **not** needed; `/health` is enough.

### 5.7 Version / stale-backend fix

- `backend/main.py`: `APP_VERSION = "0.5.0"`, `STARTED_AT = datetime.now(timezone.utc).isoformat()`; use in `/`,
  `/health`, FastAPI `version`.
- `extension/manifest.json` and `package.json`: version `0.5.0`.
- `extension/popup/popup.js` `checkBackendStatus()`: compare `data.build.version` with
  `chrome.runtime.getManifest().version`; mismatch → status "Backend is an older version · restart Start-UnFake.cmd".
- `Start-UnFake.cmd`: before `:run`, stop an existing UnFake server on port 8001 **only if** its command line
  contains `uvicorn main:app` and `--port 8001`:
  ```bat
  powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8001 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { $p = Get-CimInstance Win32_Process -Filter ('ProcessId=' + $_.OwningProcess); if ($p.CommandLine -match 'uvicorn main:app' -and $p.CommandLine -match '8001') { Stop-Process -Id $p.ProcessId -Force } }"
  ```
  If the port is held by something else, print a clear message and exit instead of starting.

### 5.8 Extension changes

| File | Change |
|---|---|
| `extension/content/page-context.js` (new) | `globalThis.UnFakePageContext.collect(selection)` → `{url: location.href, canonical: <link rel=canonical>, title: og:title || document.title, site_name: og:site_name, published_time: article:published_time || <time datetime> in article, selection_in_article: bool}`. `selection_in_article` = the selection's common ancestor is inside `article`, `[itemprop=articleBody]`, or `main`, and **not** inside elements matching `[class*=comment], [id*=comment], aside, nav, footer, [class*=related]`. Read-only; no network. |
| `extension/shared/trusted-domains.js` (generated) | `globalThis.UnFakeTrusted = [...]` from `sources.json` tiers (all tiers). Generated by `scripts/generate_client_rules.py` (extend it); CI diff check covers it. |
| `extension/background/service-worker.js` | Context-menu path: if `new URL(tab.url).hostname` matches `UnFakeTrusted` (host == d or endsWith "."+d), run `chrome.scripting.executeScript({target:{tabId}, files:['content/page-context.js']})` then `func: () => UnFakePageContext.collect(window.getSelection())`; attach result as `page_context` in `callVerifyAPI`. Never for untrusted hosts. `importScripts('../shared/trusted-domains.js')`. OCR path: no page context. Popup manual input: no page context. |
| `extension/content/content.js` | Result modal: new verdict label `reported: "✅ Matches a published report"`, class `unfake-verdict-reported`; new "Published report" box when `result.headline_match`: matched title (link via `safeUrl`), publisher, date, "also reported by"; for `altered`, a two-column diff table from `differences` (textContent only). Banner for `old`. Keep all rendering via `el()`/`textContent`. |
| `extension/content/content.css` | Styles for `.unfake-verdict-reported`, `.unfake-headline-box`, `.unfake-diff-table`. |
| `extension/manifest.json` | Add `content/page-context.js` to `web_accessible_resources`? **Not needed** (executeScript with files works under activeTab). Version bump only. |

### 5.9 Documentation

- `README.md` privacy section: "When you verify text selected on a trusted news site, the page address, headline and
  publication date are sent to your local backend. No other page data is sent. The backend periodically downloads
  public RSS headline feeds from the listed outlets."
- `docs/API_CONTRACT.md`: `page_context`, `headline_match`, verdict `reported`, new `evaluation_method` values.
- `docs/verdict-rules.md`: new section "0. Headline Match stage" with the decision and mapping tables.
- `docs/ARCHITECTURE.md`: replace the flow with Section 3's diagram.
- `docs/CHANGELOG-eval.md`: entry with headline-match metrics.

---

## 6. Exact files to modify / create

| File | Action |
|---|---|
| `backend/data/feeds.json` | create |
| `backend/services/feeds.py` | create |
| `backend/db/headlines.py` | create |
| `backend/services/text_compare.py` | create |
| `backend/services/headline_match.py` | create |
| `backend/scripts/check_feeds.py` | create (verify feed URLs; prints status only) |
| `backend/scripts/evaluate_headlines.py` | create (offline evaluation of the matcher, Section 9) |
| `backend/api/schemas.py` | modify (Verdict.REPORTED, PageContext, HeadlineDifference, HeadlineMatch, fields) |
| `backend/api/router.py` | modify (stage, early return, budget creation, health) |
| `backend/services/retrieval.py` | modify (`retrieve_evidence(extra_evidence=...)`) |
| `backend/config.py`, `backend/.env.example` | modify (settings in 4.3) |
| `backend/data/verdict_policy.json` | modify (`headline_match` block, `gemini_max_calls_with_headline_judge`) |
| `backend/main.py` | modify (APP_VERSION, STARTED_AT, refresher lifespan) |
| `backend/scripts/generate_client_rules.py` | modify (also write `extension/shared/trusted-domains.js`) |
| `backend/tests/conftest.py` | modify (`FEEDS_ENABLED=False`, isolated `ARCHIVE_PATH` already) |
| `backend/tests/test_feeds.py`, `test_headline_index.py`, `test_text_compare.py`, `test_headline_match.py`, `test_headline_api.py` | create |
| `tests/fixtures/headlines/*.xml` | create (sample RSS/Atom feeds, incl. malformed + entity bomb) |
| `tests/fixtures/eval_headlines.jsonl` | create (Section 9) |
| `extension/content/page-context.js` | create |
| `extension/shared/trusted-domains.js` | generated |
| `extension/background/service-worker.js` | modify |
| `extension/content/content.js`, `content.css` | modify |
| `extension/popup/popup.js` | modify (version check) |
| `extension/manifest.json`, `package.json` | version bump |
| `tests/extension.test.cjs` | modify (page-context only for trusted hosts; reported/altered rendering) |
| `Start-UnFake.cmd` | modify (stop stale UnFake server) |
| `README.md`, `docs/API_CONTRACT.md`, `docs/verdict-rules.md`, `docs/ARCHITECTURE.md`, `docs/CHANGELOG-eval.md` | modify |

---

## 7. Step-by-step implementation (phases)

Each phase ends with: `pytest` green, `node --test tests/extension.test.cjs` green, `generate_client_rules` with no
diff, synthetic mock eval `false_supported_count == 0`.

**Phase A — Stale backend fix (½ day).** 5.7. Tests: `/health` contains `build.version`; popup test for version
mismatch message.

**Phase B — Feeds + index (1–1½ days).** 5.1–5.3. `check_feeds.py` run once live (owner approval: makes outbound
requests to news sites) and disable failing feeds. Tests: parse RSS 2.0 + Atom fixtures; HTML stripped; title
suffixes removed; DOCTYPE/ENTITY rejected; oversize body rejected; untrusted link hosts dropped; upsert dedups by
canonical URL; prune; FTS search finds Tagalog stem variants; refresher never raises on network errors; lifespan
starts/stops the task when enabled and not in tests.

**Phase C — Matcher (1½ days).** 5.4–5.5 without Gemini judge first, then the judge behind the flag. Tests in
Section 9.

**Phase D — Router + API (½ day).** 5.6 and schema 4.2. Tests: decisive match returns early without calling
`understand_claim`/Tavily/Gemini (monkeypatch to raise); non-decisive injects evidence; `reported` vs `supported`
config switch; high-stakes single-outlet not decisive; response validates against schema.

**Phase E — Page context (1 day).** 5.8 extension pieces + backend `PageContext` validation. Tests: untrusted host →
no `page_context` sent (JS); `selection_in_article=false` → page not used as match (Python); spoofed `url` with
untrusted host dropped by validator.

**Phase F — UI (1 day).** Modal rendering, CSS, diff table. JS tests render `reported`, `altered`, `old`.

**Phase G — Evaluation + docs (1 day).** Section 9 dataset and `evaluate_headlines.py`; docs 5.9.

---

## 8. Validation rules and edge cases

- **Normalization before matching:** `normalize_claim` (datelines, broadcast prefixes, quotes) on the claim; titles
  cleaned of outlet suffixes; both folded (accents, case, punctuation).
- **Truncated selections** (user copies half a headline): containment is claim→published, so a shorter claim fully
  contained in the headline scores 1.0 — require ≥ 5 content tokens for `exact`; 3–4 tokens → treat as `near` and
  require the page-context or ≥ 2 outlets to be decisive.
- **Longer claim than headline** (headline + lead paragraph): score against title+summary[:300] and against the
  first 2 sentences of the claim; take the max.
- **Filipino vs English versions** of the same story: containment uses `claim_understanding._CROSS_LINGUAL_HINTS`
  and `slot_comparison._OD_SYNONYM_GROUPS`; if still < near_threshold, only the Gemini judge can call it
  `paraphrase`.
- **Numbers:** `₱20`, `20 pesos`, `P20` normalize to `20`; thousands separators removed; years excluded (handled as
  dates). Any claim number missing from a same-story headline that contains a different number → `altered`.
- **Negation:** "hindi", "walang", "not", "no" on one side only → `altered` (field `negation`).
- **People:** different resolved person ids → `altered` (field `person`); unresolved names compared as tokens.
- **Dates:** claim with an explicit day different from the published text's explicit day (same story) → `altered`;
  publication date alone never creates a date difference.
- **Fact-check titles repeating the claim:** must be `fact_check` → contradicted, never `exact`.
- **Opinion/satire/sponsored sections:** never matches.
- **Old news:** match older than 30 days → `old` (still shows the real headline).
- **Same outlet, multiple URLs** (`/amp`, syndicated sister site): counted once via `publisher_group_for_url`.
- **Page context spoofing:** only accepted if the URL host is trusted; the page match also requires
  `selection_in_article`; the claim must still score ≥ near_threshold against the page title or summary *or* the
  selection came from the article body (the user is quoting the article → `reported` with `via="page"`).
- **Facebook / untrusted pages:** no page context; index/search path only.
- **Empty index** (first start, feeds offline): matcher falls back to Tavily lookup; then normal pipeline.
- **Timeouts:** headline stage gets at most 4 s (`HEADLINE_STAGE_TIMEOUT_SECONDS`), then the normal pipeline runs.
- **Prompt injection** in feed titles/summaries: treated as data; only displayed via `textContent`; sent to Gemini
  only inside JSON payload with the "untrusted data" system prompt.

---

## 9. Testing requirements

### 9.1 Unit tests (new files)
- `test_text_compare.py`: containment/jaccard; numbers (₱/P/pesos); negation EN/TL; diff_details for each field.
- `test_feeds.py`: Section 7 Phase B list (all offline with fixture XML and `httpx.MockTransport`).
- `test_headline_index.py`: initialize idempotent; `user_version`; upsert/prune/search; WAL concurrency smoke.
- `test_headline_match.py`:
  - exact Philstar headline → `exact`; truncated 6-word selection → `exact`; 3 words → not decisive alone.
  - same headline from Philstar + GMA → `also_reported_by` has GMA; verdict `supported`.
  - number changed (₱20 vs ₱45) → `altered` with `{"field":"number","claim_value":"20","published_value":"45"}`.
  - person changed (Sara → Rodrigo Duterte) → `altered` (`person`).
  - "approved" vs "rejected" → `altered` (`outcome`); negation added → `altered` (`negation`).
  - VERA Files "FALSE: …" repeating the claim → `fact_check` → contradicted.
  - opinion URL → skipped; 2025 headline → `old`.
  - different story sharing words but no shared entity → `none`.
  - high-stakes single outlet → not decisive.
  - Gemini judge: mocked `same_report=true` with a code-detected number difference → still `altered`.
- `test_headline_api.py`: early return (other stages forbidden via monkeypatch), schema fields, config switch D1,
  `page_context` validation (trusted vs untrusted URL, `selection_in_article`).

### 9.2 Extension tests (`tests/extension.test.cjs`)
- `page_context` attached only when the tab host is trusted; never for facebook.com.
- Modal renders `reported`, `altered` (diff table), `old` banner; links use `safeUrl`.
- Popup shows version-mismatch status.

### 9.3 Offline evaluation (`tests/fixtures/eval_headlines.jsonl`, `scripts/evaluate_headlines.py`)
Owner-supplied/approved real data (do not invent current events):
- 50 real recent headlines (EN + Filipino) captured from the feeds with URL and date → expected `exact|near`.
- 50 altered versions (one detail changed each: number, person, outcome, negation, date) → expected `altered`.
- 20 fact-check headlines → expected `fact_check`.
- 20 unrelated/unreported → expected `none`.
- 10 old headlines (> 30 days) → expected `old`.
Runs against a fixture index (no network). Reports per-kind precision/recall and **false approvals**.

All existing tests (currently 314 backend + 13 extension) must keep passing.

---

## 10. Acceptance criteria

1. `pytest`, extension tests, `generate_client_rules` diff check all pass.
2. Offline headline eval: exact/near recall ≥ 95%; **altered → approved = 0**; fact-check → approved = 0;
   unrelated → approved ≤ 1%; old-news detection ≥ 90%.
3. Synthetic pipeline eval (`evaluate_claims --mode mock --split both`): `false_supported_count == 0`, accuracy not lower.
4. Live (owner-approved): selecting the headline text on a Philstar article returns `reported`/`supported` in
   ≤ 1.5 s (page path); pasting a headline seen in the index returns in ≤ 1.5 s; an altered version (number changed)
   returns "Altered headline" showing both values.
5. A stale backend on port 8001 is either replaced by `Start-UnFake.cmd` or reported in the popup.
6. Docs updated (5.9).

---

## 11. Constraints — must NOT change

- Do not relax existing verdict rules (independence, high-stakes, staleness, COI) for the **normal** pipeline.
- `reported` must never be produced by the model; only by the headline matcher's code rules.
- Never send page data for untrusted sites; never send cookies, page HTML, or browsing history.
- No new runtime dependencies (stdlib XML, existing `httpx`, `sqlite3`); Python 3.10 compatible.
- Do not modify the `evidence` / `evidence_fts` tables; new tables only, versioned with `PRAGMA user_version`.
- Do not hand-edit `extension/shared/rules.js` or `trusted-domains.js` (generated).
- All UI rendering via `textContent`/`el()`; links only through `safeUrl`.
- Tests never touch the network (feeds, Tavily, Gemini all mocked; refresher disabled in tests).
- Do not log claim text, feed contents, or provider bodies (labels/counters only).
- Live feed checks and live verification runs require the owner's approval (outbound traffic / API quota).

---

## 12. Decisions needed (defaults in bold)

| # | Decision | Options |
|---|---|---|
| D1 | Single-outlet match label | **new verdict `reported` ("✅ Matches a published report")** / map to `supported` |
| D2 | Background RSS refresh | **on, every 15 min while the backend runs** / off (Tavily-only lookup) |
| D3 | Send page address + headline for trusted sites | **yes, trusted list only** / no |
| D4 | Old-news threshold | **30 days** / other |
| D5 | High-stakes single-outlet match | **not decisive (continue normal pipeline)** / decisive with warning |
| D6 | Gemini paraphrase judge | **on (1 extra call, budget 4 only when used)** / off |

---

## 13. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Feed URLs change or block automated access | `check_feeds.py`, per-feed enable flag, Tavily fallback, `/health` shows newest item per feed |
| "Reported" misread as "true" | Explanation text + UI note; fact-check precedence; altered detection |
| Recycled old headlines approved | `old` kind with date banner |
| Altered headline slips through as `exact` | Detail guards run on every match; offline altered set must have 0 approvals |
| Index grows unbounded | Retention pruning; one row per canonical URL |
| Extra latency when no match | Stage capped at 4 s; index lookup is local; Tavily lookup only when index has nothing |
| Model judge over-approves paraphrases | Judge can only confirm when code finds no differences; can never override a difference |
