# UnFake Verdict Rules & Decision Table (Phase F.1 + Phase H)

This document defines the authoritative deterministic code decision table used by `backend/services/verdict_rules.py`, `backend/services/slot_comparison.py`, and `backend/services/evaluator.py`. The LLM extracts per-article categorical/string slots, verbatim quotes, and article stance only; the final verdict, staleness, independence, and conflict resolution are always computed in code.

---

## 0b. Single trusted outlet -> `reported` (2026-12-01)

If support fails only because one `national_news` outlet qualifies (`independent_support_count == 1`), and there is no
qualifying contradiction, the surname is not ambiguous and there is no conflict of interest, the code rule table returns
`reported` (rule reason `single_trusted_outlet_reported`) rather than `insufficient_evidence`. The claim is still not
"supported": 2 independent outlets or an official/fact-check source are required for that. Blogs and unknown sites never
qualify. For high-stakes claims the explanation adds "Treat with caution until other outlets confirm." Articles with no
publication date are read in full first (`enrich_evidence_with_extract`), and the date is taken from the page text when
present, so a second outlet can qualify.

---

## 0a. Everyday claims: interpretation, grounded matching, claim kinds (2026-12-01)

Short, long, Taglish or misspelled text is first **interpreted**: typos and spacing are fixed after triage
(`services/claim_interpretation.normalize_informal`: "tommorow", "naka kulong"), then the model writes a clear
English restatement (`canonical_claim`, shown to the user as "Checked as"). Code **grounds** it: the rewrite may not
add people, places, numbers or other names the user never wrote and may not flip polarity (an alias such as "vp sara"
-> "Vice President Sara Duterte" and a bare surname -> a known full name are allowed); otherwise the original text is
used. A grounded rewrite that names a known person settles an ambiguous surname and is listed as an assumption.
The user can correct it (`claim_interpretation_override`).

**Claim kinds (code-decided):** `scheduled_announcement` (no classes tomorrow, power interruption on a date),
`ongoing_state` (is detained, still closed), plus the existing event / person_status / statistic / quote / policy.
Kind-specific search queries come from `data/query_templates.json` (at most 3 primary queries).

**Grounded "same claim" confirmations:** for every cited article the evaluator returns `claim_matches`
(same subject / event / place / time = yes|no|unclear). A `yes` counts only with a span copied verbatim from that
article (validated like quotes); it can turn an *unknown* slot into a match and supplies place/time anchors, but never
overrides a code-detected mismatch or conflict, and high-stakes support still needs an official source or 2 independent
outlets.

**Time rules by kind:** `ongoing_state` reports stay valid 30 days (`ongoing_state: 30`; support = 2 independent or 1
official/fact-check; deaths/arrests keep the high-stakes rules). `scheduled_announcement` articles must be published from
`scheduled_announcement_max_lead_days` (7) before the target date up to the day after; roundup/LIST articles are always read
in full text because their per-place list is in the body. With no qualifying announcement the answer says so ("No
announcement ... found ... as of <time>; check official pages") instead of calling the claim false.

---

## 0. Headline Match stage (runs before everything below)

`backend/services/headline_match.py` answers "did a trusted outlet publish this?" without the evidence
pipeline. Candidates come from (1) the page being read (only when the selection is inside the article body),
(2) the local headline index (RSS feeds of trusted outlets, refreshed every 15 min), (3) one targeted live search.
The matcher is code only; a model may only confirm a close paraphrase and can never override a detail difference.

**Wording** is the share of the claim's content words found in the **headline** (synonyms, Filipino/English
equivalents and person aliases normalized). The article lead is used only for long pasted text that contains the
headline itself. `exact >= 0.92`, `near 0.85-0.92`, `0.75-0.85` needs the paraphrase judge. A claim that states an
outcome word (approved, closes, wins ...) the headline never mentions is never auto-approved.

**Details must agree:** numbers (unit-normalized), people (alias-aware; a headline naming only a shared surname such as
"Duterte" cannot confirm which family member), outcome (approved/rejected, opens/closes, raises/lowers ...), negation
(only the part of the headline the claim covers), explicit calendar day and place.

| Situation | Result |
|---|---|
| A fact-checker headline rating this same claim false/misleading (verdict in capitals or leading marker; polarity and details must agree) | `fact_check` -> `contradicted` (wins over any match) |
| Clean match, 1 outlet | `reported` (or `supported` if `HEADLINE_MATCH_VERDICT=supported`) |
| Clean match, 2+ independent outlets (same independence rules as section 2) | `supported` |
| Clean match but the headline is older than 30 days and the claim names no date | `old` (real but possibly recirculated) |
| Same story (shared entity or >= 80% wording) but a detail conflicts | `altered` -> `contradicted`, with both values shown |
| Claim states a detail the headline does not mention | not a match (continues to the normal pipeline) |
| Short selection (< 5 content words) that is a fragment of a longer headline | not decisive unless 2+ independent outlets |
| High-stakes claim (policy keyword list) matched by one outlet and no `official_lgu` source | not decisive: normal pipeline runs with the headlines as extra evidence |

Opinion, editorial, sponsored and satire sections never match. Results from this stage are never archived or cached.

---

## 1. Pre-Evaluator Filtering, Categorical Schemas & Enrichment

1. **Code-Derived Claim Tense & Overrides**:
   - `is_present_tense` for staleness is always computed deterministically in code from claim markers (`ngayon`, `ngayong araw`, `today`, `now`, `currently`, `kasalukuyan`, `patuloy`, `tuloy-tuloy`, present auxiliaries `is`/`are`, and `"na"`/`"pa"` status claims without a past date) and `claim_type == "person_status"`. Gemini's `is_present_tense` flag is ignored by staleness checks and disagreements are counted (`present_tense_disagreement`, counters only — no claim text).
   - When user overrides (`subject_override`, `place_override`, `date_override`) are supplied, `claim_type` and search queries come from the deterministic path and respect the query cap (`<= 3` primary queries, `<= 2` opposite queries, each `<= 380` chars).
2. **Categorical Enums in Gemini JSON Schema**:
   - `event_type` (`EventTypeEnum`), `date_kind` (`happened | announced | unknown`), `claim_type` (`ClaimType`), and `ProviderAssessment.verdict` (`supported | contradicted | mixed | insufficient_evidence`) are enforced as enums/literals in the Gemini JSON schema. Off-taxonomy strings encountered outside schema enforcement are counted (`off_taxonomy_event_type`) and normalized through `classify_event_type` as a safety net.
3. **High-Confidence Deterministic Pre-Filter** (runs before any evaluator LLM call):
   - Hard-drop an article into `discarded` only on high-confidence mismatches:
     - **Place**: both claim and article resolve unambiguously via PSA PSGC (`ph_gazetteer.json`) to different places without containment (e.g., `Laguna` vs. `Pampanga`, `Davao City` vs. `Cebu City`). Ambiguous places (`"San Jose"`, `"Naga City"` without province) and broader hierarchy matches (`"Cavite"` article for `"Bacoor"` claim → `contained`) are **kept** as weak evidence.
     - **Date / Range / Recurrence**:
       - Explicit ranges (`"Nov 10 to 14"`, `"hanggang Nov 30"`, `"simula Nov 28"`) and recurring schedules (`"every Saturday from June 7 to 28, 2025"`, `"tuwing Sabado"`): a resolved claim date **inside** the range (and matching weekday when recurring) is `match`; **outside** is `mismatch` (hard-dropped when explicit in text).
       - The `±3`-day comparison window applies to **single dates only**, never to explicit date ranges or recurring schedules.
       - Explicit different year (`2023` vs. `2026`), or explicit single-date event dates (`date_source == "article_text"`) more than `3` days apart, are hard-dropped. Missing or fallback-only dates stay `unknown`/weak.
     - **Event type**: clearly different normalized `category:object` (e.g., `distribution:rice` vs. `distribution:laptop`), except `person_status` claims allow `status:alive_activity` alongside `status:*`. Unclear events stay `unknown`.
     - **Subject (`person_status`)**: distinct given name or generation suffix (`Jr.` vs. `Sr.`).
   - If **all** retrieved articles are discarded, return `insufficient_evidence` immediately with **0 Gemini evaluator calls**.
4. **Pre-Evaluation `/extract` Enrichment**:
   - Enrich up to 3 top surviving URLs lacking claim place/date anchors via Tavily `/extract`, bounded by `MAX_EXTRACT_CALLS_PER_CLAIM` (`1` by default) and `min_extract_seconds` (`12.0s`).
   - Validate verbatim quotes against the exact `snippet` shown to the model (capped at `8,000` chars). If a claim specifies `where` or `when`/`resolved_date`, a supporting citation's verbatim quote itself must contain that anchor.
   - If an optional step (such as `/extract` enrichment or semantic reranking) is skipped due to budget/missing optional dependency, verification keeps its computed verdict and appends a warning noting what was skipped.

---

## 2. Source Tiers, State Media, Ownership & Conflict of Interest

- **Tiers** (`backend/data/sources.json`):
  - **Top-tier**: `official_lgu` (constitutional agencies, LGUs, executive departments, `gov.ph`), `fact_checker` (`verafiles.org`, `tsek.ph`, `factcheck.afp.com`).
  - **Standard/lower-tier**: `state_media` (`pna.gov.ph`, `pia.gov.ph`, `pco.gov.ph`), `national_news`, `other`.
  - **`state_media` restriction**: `pna.gov.ph`, `pia.gov.ph`, and `pco.gov.ph` belong to a single independence group (`state_media_group`) at **standard tier** (`state_media`). They **never** satisfy the `official_lgu` requirement for high-stakes support and count at most as 1 independent standard-tier source.
- **Conflict-of-Interest (COI) Rule** *(PROPOSED FOR REVIEW)*:
  - > **[PROPOSED WORDING FOR USER REVIEW]**: *"An `official_lgu` source alone is not sufficient to support or refute a claim about that same office's own conduct, integrity, audit/legal compliance, or institutional performance (for example, allegations of corruption, anomalies, election tampering, fund misuse, misconduct denials, or self-reported performance ratings). Such claims require corroboration from at least one independent external source (`fact_checker` or non-affiliated `national_news`/`other` outlet). Primary operational announcements issued by an agency about its own scheduled programs, advisories, or public services (e.g., DOH launching a vaccination drive or Comelec opening voter registration) remain eligible."*
- **Independence**:
  - Every entry in `sources.json["publisher_groups"]` carries a verified ownership citation URL and check date in `publisher_group_citations`.
  - Before computing title/snippet Jaccard (`>= 0.65` / `>= 0.60`) or shared `>= 8`-word quote overlap between two articles, the **claim's own text and tokens** are excluded so independent articles quoting the same viral claim are not falsely merged.
  - Articles are merged as **1 independent source** if they share: (1) `publisher_group`, (2) `tsek_coalition` attribution/overlap, (3) wire tags (`(PNA)`, `(AFP)`, `Philippine News Agency`, `via Tsek.ph`), or (4) non-claim title/snippet/8-gram overlap. Each merge logs its merge reason (`publisher_group`, `tsek_coalition`, `wire_tag`, `title_jaccard`, `snippet_jaccard`, `shared_ngram`) using counters/labels only (never article text).

---

## 3. Staleness, Debunk Exemption & Archive Freshness (Phase H)

- **Three Claim Staleness Cases** (`backend/data/verdict_policy.json`, all configurable):
  1. **Resolved date**: Claim has a resolved calendar date/range → freshness is evaluated against the claim's resolved date/range (not `today - published_date`).
  2. **Explicit present-tense claims** (code-derived: `ngayon`, `today`, `now`, `currently`, `"na"`/`"pa"` status claims, `person_status` without past date): present-tense activity/event evidence window is **`7` days** (`present_event: 7`, `person_status: 7`); `policy: 365`, `statistic: 180`, `quote: 365` unchanged.
  3. **Undated claims** (no resolved date and not explicit present-tense): undated `event` window is **`60` days**; `policy: 365`, `statistic: 180`, `quote: 365`.
  - When a decisive verdict relies on dated reporting, the result states `"based on reports up to <YYYY-MM-DD>"`.
- **Debunk Exemption (Contradiction Only)**:
  - A `fact_checker` rating or curated `local_archive` record of the same claim as false or misleading is exempt from the `event`, `policy`, and `quote` staleness windows **only when all hold**:
    1. Stance is **contradiction** (never support);
    2. It addresses the same claim (matching subject and object/place slots, no slot mismatch);
    3. It is dated (`published_date` present) and within the configurable maximum age (`debunk_exemption_max_days = 1825` days / 5 years so existing 2022–2026 enduring debunks qualify as of 2026-11-30);
    4. It names the full subject when the claim subject is named;
    5. The claim has **no explicit time markers** (`when` / `resolved_date` empty, not present-tense adverbial like `ngayon`/`today`) and is **not time-sensitive** (not `person_status`/officeholder status, price/statistic, law in force, or ongoing program).
  - Result states `"rated false by <source> on <date>"` (plus `"based on reports up to <date>"`). If qualifying newer conflicting support exists, verdict becomes `mixed`.
- **Archive `time_sensitive`, `review_after` & Phase H (`person_status` / `unavailable`)**:
  - `EvidenceRecord` defines optional `time_sensitive: bool | None = None` (defaults in code via `is_claim_time_sensitive`) and `review_after: date | None = None` (defaults in code to `published_date + debunk_exemption_max_days`). The 4 seed records in `archive.json` stay untouched.
  - Exact archive matches (`exact_archive_match`) apply the same staleness and debunk-exemption rules.
  - **Phase H**: `person_status` verdicts are excluded from permanent archiving (or expire after short TTL `archive_person_status_ttl_days = 7` days). **`unavailable` results are never archived or cached.**

---

## 4. Verdict Decision Table

| Case | Qualifying Support (`support_passes`) | Qualifying Contradiction (`contradict_passes`) | Final Verdict |
|---|---|---|---|
| **All articles discarded** | No | No | `insufficient_evidence` |
| **Weak support only** (`contained` place, `unknown` claim slot, `announced_vs_happened`, missing `published_date`, `partial` subject, or quote missing place/date anchor) | No | Check contradicting rules | `insufficient_evidence` (unless contradicted passes) |
| **Single standard-tier source** (1 `national_news`, `state_media`, or `other`) | No | No | `insufficient_evidence` |
| **Conflict-of-interest single official source** (only `official_lgu` of the same office on self-conduct/performance claim) | No (needs >= 1 independent external source) | No (needs >= 1 independent external source) | `insufficient_evidence` |
| **Standard claim — Strong support** | `>= 1` non-COI `official_lgu`/`fact_checker` **OR** `>= 2` independent sources; all claim slots match; non-stale; quote anchored | No | `supported` |
| **High-stakes claim** (`death`, `arrest`, `resignation`, `impeachment`, `hospitalization`, `election_results`, `disaster`, `martial_law`, `public_health_emergency`) | `>= 1` non-COI `official_lgu` (`state_media` excluded) **OR** `>= 2` independent publishers; all claim slots match; non-stale | Check contradicting rules | `supported` only if official or `>= 2` independent; else `insufficient_evidence` |
| **Positive contradiction** (non-stale or exempt `fact_checker` false/misleading rating, official denial, or recent activity) | No | `>= 1` non-COI `fact_checker`/`official_lgu` **OR** `>= 2` independent sources | `contradicted` |
| **Surname-only `person_status` claim** (e.g., `"Marcos patay na"`) | Always weak (`partial` subject) → No | `>= 1` non-stale (`<= 7d`) `fact_checker` rating false naming **assumed full name**, **OR** `>= 2` independent recent (`<= 7d`) sources | `contradicted` (`"contradicted, assuming <full name> (as of <date>); other people with the surname, including any deceased namesake, were assumed not to be meant"`) else `insufficient_evidence` |
| **Conflicting — Top-tier vs `<= 1` independent lower-tier** | Lower-tier only (`<= 1` independent) | Includes `fact_checker` or `official_lgu` | `contradicted` |
| **Conflicting — Top-tier vs `<= 1` independent lower-tier (reverse)** | Includes `fact_checker` or `official_lgu` | Lower-tier only (`<= 1` independent) | `supported` |
| **Conflicting — Top-tier vs `>= 2` independent lower-tier OR Peer-level** | Yes | Yes (`>= 2` independent lower-tier vs top-tier, or peer top-tier/lower-tier on both sides) | `mixed` |
| **High-stakes opposite polarity** (code = `supported` and model = `contradicted`, or vice versa) | — | — | `insufficient_evidence` (`high_stakes_polarity_downgrade` counted) |
| **Provider / Deadline Unavailable** (HTTP 429, timeout, validation failure after 1 allowed retry, or deadline guard before eval) | — | — | `unavailable` (`"Couldn't complete verification. Try again."`, never cached/archived, counted separately) |

---

## 4a. Real-Claim Accuracy Amendments (2026-11-30)

These amend sections 1–4; where they conflict, this section wins.

- **Identity:** subjects resolve through `officeholders.json["people"]` aliases (`VP Sara` = `Sara Duterte`). Two
  mentions of the same known person always `match`; different known people always `mismatch`. Titles never count
  as entities that must appear in an article. A known person named anywhere in the article counts as a subject match.
- **Contradicting details are kept:** an opposite outcome (approved vs rejected, slain vs unharmed) or a different
  number on an otherwise matching story yields `event_type = "conflict"`, not a hard drop. Such articles cannot
  support the claim (`conflicting_detail`) but qualify as contradiction. Unrelated stories are never `conflict`.
- **Places:** an article place inside the claim's broader area is a `match` (claim *Central Mindanao*, article
  *Tacurong City*); an article broader than the claim stays `contained` (weak).
- **Weak evidence:** only *blocking* weak reasons stop support for ordinary claims (`announced_vs_happened`,
  `conflicting_detail`, broader place for city/province claims, unknown place not in the text, unknown date when the
  claim has a day, unknown event with < 2 matched anchors, partial/unknown subject on `person_status`). High-stakes
  claims treat **every** weak reason as blocking.
- **Quote anchors:** for ordinary claims the place/date anchor may appear in the cited article's title or lead
  (first 600 chars) **if** the quote itself shares a claim content word. High-stakes claims still need it in the quote.
- **Claim type:** `person_status` requires a status predicate in code (death, arrest, hospitalization, resignation…);
  otherwise the claim is an `event` (`claim_type_override` counter).
- **Selection & search:** candidates are ranked by lexical relevance (+ semantic score when enabled) and selected with
  at most 2 per publisher group in the first pass (`MAX_EVIDENCE=10`); a fact-checker item is guaranteed a slot.
  Searches mix Tavily `news` and `general` topics and always include a fact-checker-scoped query (≤ 4 calls).
- **Gemini budget:** 3 calls per claim (understanding, evaluation, one validation retry). Citation quotes must be at
  least 12 characters and 3 words; contradicting citations on open-domain claims must be about the claim.

## 5. Semantic Retrieval Safety & Operational Notes (Phase D Follow-up)

- **Model & Pinning**: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` pinned to revision `e8f8c211226b894fcb81acc59f3b34ba3efd5f42` with `trust_remote_code=False` and `use_safetensors=True` preference.
- **Download Size & First-Run Behavior**: On first run with `EMBEDDING_PROVIDER=local`, Hugging Face downloads the pinned snapshot (~`450–470 MB` cached under `~/.cache/huggingface/hub/`). Subsequent server startups warm directly from local cache (`local_files_only=True`) with zero runtime network fetches.
- **Privacy Difference Across Embedding Providers**: `EMBEDDING_PROVIDER=local` embeds claims and snippets locally in-process; `EMBEDDING_PROVIDER=gemini` transmits claim/document text to Google's Gemini embedding endpoint (`generativelanguage.googleapis.com`).
- **Rerank Scope**: `semantic_rerank_evidence` scores **all** deduplicated candidates before keeping `MAX_EVIDENCE` (`8`), and is strictly for relevance ordering (never verdict overrides).
