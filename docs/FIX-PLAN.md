# UnFake — Implementation Plan: Make Verification Work on Real Claims

Status: proposed · Date: 2026-11-30 · Branch: `feat/phase-af-reliability`

## 1. Problem statement

UnFake answers **"Insufficient Evidence" for claims that are widely and reliably reported**.
Example: *"VP Sara haharap sa impeachment"*. A live trace on 2026-11-30 showed:

- Tavily returned **19 relevant articles** (Philstar, GMA, ABS-CBN, PNA, VERA Files).
- Only the **first 8, in arrival order**, were kept — 4 of them from Philstar (one publisher group).
- **4 of the 8** were then hard-discarded as "Mismatched on subject" (GMA, VERA Files among them).
- The Gemini-cited Philstar article was rejected by the rule table (`slot_mismatch:subject`).
- Result: 0 independent qualifying sources → `insufficient_evidence`.

The same shape appears on other headlines (e.g. *"Midwife slain, nurse injured in gun attacks in
Central Mindanao"*: 9 of 10 articles dropped, the survivor held back as a single source).

### Root causes

| # | Root cause | Where | Effect |
|---|---|---|---|
| R1 | Person matcher treats the **last remaining token as the surname**. "VP Sara" → surname `sara`; "Sara Duterte" → surname `duterte` → mismatch | `slot_comparison._normalize_person_name`, `_compare_subjects` | Every article naming the person fully is discarded |
| R2 | Titles/abbreviations (`VP`, `Pres.`, `Sen.`) are treated as **entities that must appear verbatim** | `slot_comparison.check_open_domain_anchors` (entities step), reused in `verdict_rules` quote check | "Vice President Sara Duterte" ≠ "VP" → `different_entity` mismatch; `quote_missing_anchor` |
| R3 | Evidence is cut to `MAX_EVIDENCE=8` **without ranking or publisher diversity** (rerank is off by default) | `retrieval.retrieve_evidence` | One outlet fills the slots; the 2-independent-source rule becomes unreachable |
| R4 | The deterministic pre-filter **hard-drops contradicting evidence** (opposite outcome, different number) | `slot_comparison.check_open_domain_anchors` → `_hard_mismatch_slots` | False claims return `insufficient_evidence` instead of `contradicted` |
| R5 | Tagalog **"may"** (and `mar`, `set`, `ago`, `dis`) parsed as a month | `claim_understanding._MONTHS`, `triage.TEMPORAL_PATTERN` | Wrong dates → every current article fails the date check |
| R6 | `place == "contained"` is **symmetric**: a city article for a regional claim is "weak" | `gazetteer.compare_places`, `slot_comparison.compare_article_slots` | Correct, more specific reports can't support broad claims |
| R7 | Gemini budget of 2 is consumed by understanding + evaluation → **validation retry never happens** | `router.py:336`, `evaluator.py:388` | One imperfect LLM answer → `unavailable` |
| R8 | Quote grounding accepts **1-character quotes**; contradicting quotes skip anchor checks | `evaluator.Citation`, `_quote_is_grounded`, `verdict_rules` | Weak anti-hallucination guarantee (opposite risk to R1–R6) |
| R9 | Rules were tuned on a **synthetic dataset dominated by negative cases** (8 of 33 verdict cases expect `supported`, 1 real claim) | `tests/fixtures/eval_synthetic.jsonl`, `real-claims.jsonl` | Over-strict system; no measurement of real-world recall |

R9 is the meta-cause: every safeguard was added to prevent false "supported" on synthetic
traps, and nothing measured how often true, well-reported claims came out "supported".

## 2. Definition of "works properly"

Measured on a **real-claim benchmark** (Phase 0) with recorded replays:

| Metric | Target | Why |
|---|---|---|
| Recall on widely reported true headlines (`expected=supported`) | **≥ 75%** supported | The core complaint |
| Recall on published debunks (`expected=contradicted`) | **≥ 70%** contradicted | Primary purpose: catching misinformation |
| False "supported" on false/unreported claims | **≤ 3%** | Keep the safety property |
| False "contradicted" on true claims | **≤ 3%** | Don't smear true reports |
| `unavailable` rate (live) | **≤ 5%** | Reliability |
| p90 latency (live) | **≤ 30 s** | Usability |
| Fabricated citation / URL | **0** | Non-negotiable |

`insufficient_evidence` remains the correct answer for unreported or genuinely ambiguous claims.

## 3. Guiding principles

1. **Measure before and after every change** against the real benchmark, in replay mode (free, deterministic).
2. **Never discard evidence the evaluator needs.** The deterministic pre-filter may only drop
   articles that are clearly about a *different* event (different place, different year). Anything
   that could *contradict* the claim goes to the evaluator, flagged.
3. **Identity resolution, not string equality.** People, titles, places and dates are compared as
   resolved entities with aliases.
4. **Strictness scales with stakes.** High-stakes claims (death, arrest, disasters) keep the strict
   rules; ordinary news claims use proportionate ones.
5. **Small, test-first steps.** Each step lands with a regression test reproducing the failure.

## 4. Phases

Order is chosen so the user-visible bug is fixed first and every later change is measurable.

---

### Phase 0 — Safety net and real benchmark (prerequisite, ~1 day)

**0.1 Commit the current work.** The whole Phase B–H pipeline (`budget.py`,
`claim_understanding.py`, `slot_comparison.py`, `verdict_rules.py`, `gazetteer.py`, data configs)
is untracked. Commit it as-is on this branch before changing behaviour.

**0.2 Build `tests/fixtures/real-claims.jsonl` to ~60 claims** (same schema as the existing record):

| Bucket | Count | Source of truth |
|---|---|---|
| True current headlines (EN) | 15 | Headlines from ≥ 2 national outlets in the last 14 days |
| True current headlines (Filipino/Taglish) | 10 | Rewritten/Pilipino Star Ngayon/GMA Balita headlines |
| Debunked claims | 15 | VERA Files / Tsek.ph / AFP Fact Check ratings (≤ 2 years) |
| Altered true claims (wrong number, place, date, outcome) | 10 | Mutations of the true headlines |
| Unreported / unverifiable | 10 | Plausible but unreported local claims |

Must include: *VP Sara haharap sa impeachment*, *Midwife slain, nurse injured…*, title/alias variants
(`VP Sara`, `PBBM`, `Sen. Bam Aquino`), a Tagalog `may N patay` claim, a regional-place claim.
Mark ~⅓ as `held_out` and never tune against them.

**0.3 Record live replays once** so iteration costs nothing:

```powershell
cd backend
& ..\.venv\Scripts\python.exe -m scripts.evaluate_claims ..\tests\fixtures\real-claims.jsonl --dataset-kind real --mode live --split all --record-replay ..\tests\fixtures\replays\real-2026-11.json --output ..\test-results\real-baseline-live.json
```

Then every later step runs:

```powershell
& ..\.venv\Scripts\python.exe -m scripts.evaluate_claims ..\tests\fixtures\real-claims.jsonl --dataset-kind real --mode replay --replay ..\tests\fixtures\replays\real-2026-11.json --split all --output ..\test-results\real-step.json
```

Note: replay only covers recorded requests. Steps that change search queries (Phase 3.2) need a
re-record; keep the old replay for comparison.

**0.4 Add per-case diagnostics to the eval output**: for each case record why each retrieved
article was dropped (`low_anchor_overlap`, pre-filter slots, rule `why_not_qualifying`). This turns
"insufficient" into an actionable breakdown. (`evaluate_claims.py` result rows + `router` already
expose `discarded_summary`/`closest_matches`.)

**Exit criteria:** baseline numbers recorded for all §2 metrics.

---

### Phase 1 — Stop discarding the right evidence (fixes the reported bug, ~2–3 days)

#### 1.1 Person identity resolution (R1)

*Files:* `services/slot_comparison.py`, `services/claim_understanding.py`, `data/officeholders.json`.

- Add `aliases` to each officeholder entry, keyed by a canonical name:
  ```json
  "sara_duterte": {
    "canonical": "Sara Duterte",
    "aliases": ["Sara Duterte", "VP Sara", "Inday Sara", "Sara Z. Duterte", "Vice President Duterte",
                "VP Duterte", "Sara Duterte-Carpio"],
    "role": "Vice President of the Philippines", "since": "2022-06-30"
  }
  ```
  Same for Marcos Jr. (`BBM`, `PBBM`, `Bongbong`), Rodrigo Duterte (`Digong`, `PRRD`), etc.
  Keep the existing surname-ambiguity entries; they become a lookup *into* this table.
- In `claim_understanding`, after subject extraction, resolve the subject through the alias table
  and store `subject_canonical` (+ `subject_tokens`) on `ClaimUnderstanding` (new optional fields).
  Gemini's subject is only accepted if grounded in the claim text (same check as `where`).
- Rewrite `_compare_subjects` as token-set matching against the canonical name:
  - Strip titles; compare **token sets**, not "last token = surname".
  - `match` if the article subject (or its alias resolution) has the same canonical id, or the
    claim tokens are a subset of the article name tokens (`{sara} ⊂ {sara, duterte}`).
  - `mismatch` only when both sides resolve to **different canonical people**, or share a surname
    with a conflicting given name/suffix (current Jr./Sr. logic preserved).
  - Otherwise `partial`/`unknown` (never a hard drop).
- `_hard_mismatch_slots`: a subject mismatch is a hard drop **only** for two different resolved
  canonical people.

*Tests* (`test_slot_comparison.py`): `VP Sara` vs `Sara Duterte`, `Vice President Sara Duterte`,
`VP Duterte` → match; `VP Sara` vs `Rodrigo Duterte` → mismatch; `Marcos Jr.` vs `Marcos Sr.` →
mismatch; bare `Marcos` behaviour unchanged.

#### 1.2 Titles are attributes, not required entities (R2)

*Files:* `services/slot_comparison.py`, `services/verdict_rules.py`, new `services/entities.py`.

- Create one shared module `entities.py` with: `TITLE_ALIASES` (`vp ↔ vice president ↔ bise
  presidente`, `pres ↔ president ↔ pangulo/pangulong`, `sen ↔ senator ↔ senador`, `sec ↔
  secretary ↔ kalihim`, `gov`, `rep/cong`), agency aliases (`DOH ↔ Department of Health`,
  `Comelec ↔ Commission on Elections`, …) and `normalize_entity()`. Replace the four duplicated
  honorific regexes.
- In `check_open_domain_anchors` (entities step):
  - Drop pure titles from `claim_ents` (they qualify the subject; 1.1 handles the subject).
  - Match remaining entities through aliases.
  - Only return `different_entity` mismatch when the article names a **conflicting** entity of the
    same kind (e.g. a different agency or a different resolved person). Missing entity → `unknown`.
- In `verdict_rules` quote/snippet check (the `open_domain_anchor_missing_in_quote_or_snippet`
  branch), pass the **title as well** as quote + snippet, and use the same alias-aware matcher.

*Tests:* the exact GMA headline from the trace → `what=match`; "DOH" claim vs "Department of
Health" article → match; "DOH" vs "DepEd" → mismatch.

#### 1.3 Rank and diversify before truncation (R3)

*Files:* `services/retrieval.py`, `config.py`.

- Add a cheap **lexical relevance score** always available (no embeddings needed): anchor-token hits
  over title + snippet (reuse `_filter_low_anchor_overlap` tokens), a bonus for title hits, for a
  resolved subject/place match, and for freshness relative to the claim date.
- Sort by: exact archive match → relevance score → (semantic score if enabled).
- Select with **publisher-group round-robin**: at most 2 items per `publisher_group_for_url`
  group in the first pass; fill remaining slots afterwards. Prefer at least one `fact_checker`/
  `official_lgu` item if any were retrieved.
- Raise `MAX_EVIDENCE` to 10 (configurable `MAX_EVIDENCE` env); the evaluator prompt already caps
  snippets. Watch latency/token metrics in the eval.

*Tests:* 6 Philstar + 2 GMA + 1 VERA Files + 1 ABS-CBN input → selection contains ≥ 4 distinct groups.

#### 1.4 Keep contradicting evidence (R4)

*Files:* `services/slot_comparison.py`, `services/evaluator.py`, `services/verdict_rules.py`.

- In `check_open_domain_anchors`, `opposite_outcome`, `opposite_outcome_slain_vs_injured` and
  `conflicting_number` return a new status `conflict` (not `mismatch`) with the reason.
- `_hard_mismatch_slots` ignores `conflict`; such articles stay in `kept` with
  `slot_comparison.conflict_reason`.
- In `apply_verdict_rule_table`, a **contradicting** citation on a `conflict` article qualifies as
  contradiction (subject/place/date must still match or be unknown). A **supporting** citation on a
  `conflict` article is blocked (`conflicting_detail`).
- Date: an explicit different *day* within the same event window for the same subject/place is
  also `conflict` (the claim has the wrong date), while a different *year* stays a hard drop.

*Tests:* "Senate approved the rice tariff bill" + "Senate rejected …" (two outlets) →
`contradicted`; "NFA rice ₱20/kilo" + "₱45/kilo" from DA (official) → `contradicted`.

#### 1.5 Tagalog "may" is not a month (R5)

*Files:* `services/claim_understanding.py`, `services/triage.py`, regenerate `extension/shared/rules.js`.

- For the ambiguous tokens `may`, `mar`, `set`, `ago`, `dis`, `sun`, `sat`: accept as month/day only
  when (a) capitalised mid-sentence **and** followed by a day and a year, or (b) followed by a day
  number and the sentence is English (no Tagalog function words `ng/sa/na/ang` within 3 tokens), or
  (c) preceded by `noong/nitong/buwan ng`. `Mayo` always counts.
- Remove bare `may` from `TEMPORAL_PATTERN`; keep `mayo` and "May" only in the
  `May \d{1,2}, \d{4}` form. Run `python -m scripts.generate_client_rules`.

*Tests:* "May 3 patay sa sunog sa Tondo" → no date; "May 3, 2026 fire in Tondo" → 2026-05-03;
"noong May 3" → May 3; triage of "May bagong bagyo…" unchanged acceptance but without a time anchor.

**Phase 1 exit criteria:** VP Sara claim → `supported` in replay; supported-recall up by ≥ 30
points; false-supported ≤ 3%; full test suite green.

---

### Phase 2 — Proportionate verdict rules (~2 days)

#### 2.1 Directional place containment (R6)
- `compare_places` returns `narrower` (article inside claim area, e.g. claim *Central Mindanao*,
  article *Tacurong City*) vs `broader` (article *Philippines*, claim *Bacoor*).
- `narrower` → treated as `match` for support. `broader` stays weak.
- Update `_aggregate_slot_status`, schemas (`SlotOutcomeItem.status` gains no new public value:
  map `narrower→match`, `broader→contained`).

#### 2.2 Weak-evidence reasons become graded
In `compare_article_slots`, split `weak_reasons` into **blocking** and **advisory**:
- Blocking: `subject_partial` on high-stakes claims, `announced_vs_happened`, `broader_place_contained`
  when the claim names a specific place, `date_unknown` when the claim has an explicit day.
- Advisory (do not block support): `event_unknown` when open-domain content overlap matched,
  `subject_unknown` when the subject is not person-specific, `place_unknown` when the claim's place
  appears verbatim in the article title/snippet.
`verdict_rules` blocks support only on blocking reasons; advisory reasons surface in
`closest_matches`/UI.

#### 2.3 Quote-anchor rule scoped correctly
`quote_contains_claim_anchor` currently requires the place/date **inside the quote**. Change to:
anchor must appear in the quote **or** the article title/lead (first 600 chars) of the same cited
article. Keep "quote only" for high-stakes claims.

#### 2.4 `person_status` only for true status claims
Gemini classified "haharap sa impeachment" as `person_status` (7-day window, strict subject rules).
After merge, require `STATUS_PREDICATES_PATTERN` (death/arrest/hospital/resign…) to match in code;
otherwise downgrade to `event` and record a `claim_type_override` counter.

#### 2.5 Independence rule stays, but is now reachable
Keep "≥ 1 top-tier or ≥ 2 independent". With 1.3 diversity this becomes achievable. Do **not**
relax it for high-stakes claims. Fix the `would_support_if_single_source` counter to report per
benchmark run so we can judge whether a "1 national outlet + 1 regional outlet" rule is warranted
later (decision point, not part of this plan).

**Phase 2 exit criteria:** supported-recall ≥ 75%, contradicted-recall ≥ 70%, false rates ≤ 3%
on held-out.

---

### Phase 3 — Retrieval quality (~1–2 days)

#### 3.1 Better low-anchor filter
`_filter_low_anchor_overlap` counts Tagalog function words and claim-only words as anchors. Use
the same stop-word list as `slot_comparison._OD_STOPWORDS` plus Tagalog particles, apply the
cross-lingual hint table (`haharap ↔ face`, `patay ↔ dead`, `lindol ↔ earthquake`) and the entity
aliases from 1.2 when counting hits. Log dropped titles in eval diagnostics to check the midwife case.

#### 3.2 Query generation for Filipino/Taglish headlines
- Always include one English query built from the canonical subject + translated predicate
  (`Sara Duterte impeachment trial`) and one verbatim-headline query.
- Add a fact-check-scoped query (`include_domains = fact_checker`) for every claim, not only
  policy/statistic, so debunks are retrieved (feeds contradicted-recall).
- Requires re-recording replays (§0.3).

#### 3.3 Enable reranking when embeddings are configured
Default `RERANK_ENABLED=true` when `EMBEDDING_PROVIDER != none`; combine semantic score with the
1.3 lexical score instead of replacing it.

---

### Phase 4 — LLM stage reliability (~1 day)

1. **Budget (R7):** `GeminiCallBudget(max_calls=3)`: 1 understanding, 1 evaluation, 1 validation
   retry. Count HTTP 5xx retries separately (`http_attempts`) for quota reporting. Update
   `test_validation_retry_respects_two_call_gemini_budget` to the new contract and the docs.
2. **Grounding (R8):** `Citation.quote` min 12 characters / 3 words; `_quote_is_grounded` compares
   whitespace-normalised text; contradicting citations must pass the same subject/event anchor check
   as supporting ones (via 1.2's matcher).
3. **One Gemini client:** extract `services/gemini_client.py` (`generate_json(system, payload,
   schema, timeout)`) used by understanding, slot extraction and evaluation; removes three copies
   of the retry/parse code.
4. **Prompt:** tell the evaluator that the claim may be in Filipino/Taglish and that titles/aliases
   (VP Sara = Vice President Sara Duterte) refer to the same person.
5. **Time budget:** cap total Gemini wait so `/verifications` finishes within 60 s; surface
   `unavailable` with retained sources instead of 504.

---

### Phase 5 — Triage and client parity (~0.5 day)

- Case-sensitive acronyms: `WHO`, `UN`, `DA`, `VP` only match uppercase (separate compiled
  pattern); interrogative "who" stays case-insensitive at sentence start only when not uppercase.
- Remove `personally`, `the best`, `the worst` as automatic opinion markers unless no factual
  anchor exists.
- Questions without `?` starting with auxiliaries (`Has the DOH confirmed …`) → `QUESTION`.
- Regenerate `rules.js`; extend `test_client_parity.py` with all new cases.

---

### Phase 6 — UX that explains itself (~1 day)

- Result modal: when `insufficient_evidence`, show plain-language reasons per closest match
  ("Only one outlet reported this so far", "Article is about a different person").
- Slot checklist: compute from **qualifying** evidence, not "best status of any article", so it
  never shows all-green next to "Insufficient".
- Re-verify form: send only fields the user changed; preserve `input_type` (add `input_type` to
  `VerifyResponse`).
- Show the canonical subject in Assumptions only when it came from alias resolution.

---

### Phase 7 — Hardening and debt (parallelisable, ~1–2 days)

| Item | Change |
|---|---|
| Memory | Bound `_INDEPENDENCE_MERGE_LOG` (deque, 500) or convert to counters |
| Archive | Cache records in memory with an mtime/row-count check; vector search over a preloaded matrix; `PRAGMA user_version` migrations |
| Dead code | Remove or wire `cache_verification`; delete `_AMBIGUOUS_SURNAMES`; drop unused settings (`DEBUG`, `HOST`, `PORT`, `SEARCH_ENGINE_ID`, `RERANK_TOP_K`) |
| Local API | Require `Content-Type: application/json` and an `X-UnFake-Client` header set by the extension; reject otherwise |
| Content UI | Render modal inside a closed Shadow DOM |
| Permissions | Remove unused `tabs` permission |
| OCR | Add `fil` traineddata; run `eng+fil` |
| Docs | Update ARCHITECTURE (polling flow), verdict-rules (new statuses, budget 3, conflict handling) |

## 5. Sequencing and effort

| Order | Phase | Effort | Depends on |
|---|---|---|---|
| 1 | 0 Safety net + benchmark | 1 d | — |
| 2 | 1 Evidence retention (1.1–1.5) | 2–3 d | 0 |
| 3 | 2 Proportionate rules | 2 d | 1 |
| 4 | 4 LLM reliability | 1 d | 1 |
| 5 | 3 Retrieval quality (re-record replays) | 1–2 d | 1, 2 |
| 6 | 5 Triage | 0.5 d | — |
| 7 | 6 UX | 1 d | 2 |
| any | 7 Hardening | 1–2 d | — |

Total ≈ 10–13 working days. Phases 5 and 7 can run in parallel with 2–4.

After each step: `pytest`, `node --test tests/extension.test.cjs`, the real-benchmark replay, and
the synthetic mock run (to confirm no new false "supported"). Record numbers in
`docs/CHANGELOG-eval.md`.

## 6. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Loosening rules increases false "supported" | Held-out real benchmark + synthetic mutations run on every step; hard ceiling 3% |
| Alias table goes stale (officeholders change) | `as_of_date` + test that fails when older than 90 days; aliases sourced from the same file |
| Replays drift from live behaviour | Re-record monthly; one weekly live smoke on 10 claims |
| More evidence → higher latency/cost | MAX_EVIDENCE configurable; latency and token metrics in eval gate |
| Benchmark labelling bias | Two-person labelling for held-out claims; cite source URLs per label |

## 7. Decisions needed from the project owner

1. Accept the §2 targets (especially supported-recall ≥ 75% with false-supported ≤ 3%)?
2. Is a single `*.gov.ph` page enough to mark an ordinary claim `supported`?
3. Should "1 national outlet + 1 regional outlet" count as two independent sources?
4. Who maintains `officeholders.json` aliases, and how often?
5. Raise the Gemini budget to 3 calls per claim (≈ +50% Gemini cost on retries only)?
