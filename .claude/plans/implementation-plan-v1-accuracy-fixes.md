# Handoff: Make UnFake Verify Real Claims Correctly

> Audience: a coding model implementing this without prior context.
> Repo root: `C:\Project\Unfake` · Branch: `feat/phase-af-reliability` · Written: 2026-11-30.
> Companion overview for humans: `docs/FIX-PLAN.md` (same plan, less code detail).
> All paths below are relative to the repo root. Run Python from `backend/` with `..\.venv\Scripts\python.exe`.

---

## 1. Feature objective

UnFake (Chrome MV3 extension + local FastAPI backend) checks Philippine claims in English, Filipino
and Taglish. It currently returns **`insufficient_evidence` for claims that are widely and reliably
reported**, because the pipeline discards or disqualifies matching articles. It also returns
`insufficient_evidence` instead of `contradicted` when articles directly contradict a claim.

**Objective:** a true, widely reported claim comes out `supported`; a debunked or altered claim comes
out `contradicted`; an unreported claim stays `insufficient_evidence`. Do this without fabricating
citations and without significantly raising false "supported" verdicts.

Reference failure (reproduced live on 2026-11-30): claim **"VP Sara haharap sa impeachment"**.
Tavily returned 19 relevant articles (Philstar, GMA, ABS-CBN, PNA, VERA Files). Only the first 8 were
kept (4 from Philstar). 4 of those 8 were hard-discarded as `Mismatched on subject`. The cited Philstar
article was then rejected with `S1:slot_mismatch:subject`. Final: 0 independent sources → `insufficient_evidence`.

---

## 2. Existing architecture relevant to this task

```
extension (service-worker.js) ──POST /api/v1/verifications──► backend/api/router.py::_verify_claim
  1 services/preprocessor.normalize_claim
  2 services/triage.triage_claim                      (regex gate; mirrored to extension/shared/rules.js)
  3 services/claim_understanding.understand_claim     → ClaimUnderstanding (Gemini JSON or deterministic)
  4 services/retrieval.retrieve_evidence              archive + Tavily → dedup → _filter_low_anchor_overlap
                                                      → /extract enrich → (optional rerank) → [:MAX_EVIDENCE]
                                                      → ids renamed S1..Sn
  5 services/evaluator.evaluate_claim
       a slot_comparison.filter_articles_by_slots(hard_only=True, use_llm=False)   ← HARD PRE-FILTER
       b model_assessment (Gemini) → validate_assessment (quotes/stances)
       c slot_comparison.merge_evaluator_article_slots (recompute comps from Gemini spans)
       d verdict_rules.apply_verdict_rule_table      ← FINAL VERDICT (code, not model)
  6 router._build_phase_g_fields → slot_outcomes, closest_matches, missing_slots …
```

Key data shapes:
- **Evidence item** (dict): `id` (S1..), `archive_id`, `title`, `source_url`, `publisher` (hostname),
  `published_date` (ISO or None), `pub_date_source`, `source_tier`
  (`official_lgu|fact_checker|state_media|national_news|other`), `snippet`, `source_type`
  (`web_search|local_archive`), `relevance`, `match_method`.
- **Slot comparison** (dict per evidence id, from `slot_comparison.compare_article_slots`):
  `place`, `date`, `event_type`, `subject` ∈ `match|contained|partial|unknown|mismatch|not_applicable`,
  plus `mismatch_slots`, `weak_evidence`, `weak_reasons`, `date_kind_match`, `matched_anchors`.
- **ClaimUnderstanding** (`claim_understanding.py:329`, pydantic, `extra="forbid"`): `claim_type`,
  `subject`, `predicate`, `slots{what,where,when}`, `resolved_date`, `date_precision`, `date_range`,
  `is_present_tense`, `is_high_stakes`, `subject_ambiguous`, `assumptions`, `queries`, `opposite_queries`, `method`.
- **Config** loaded once in `backend/config.py` → `settings`: `SOURCE_TIERS`, `DOMAIN_TIER_MAP`,
  `PUBLISHER_GROUPS` (from `data/sources.json`), `OFFICEHOLDERS` (`data/officeholders.json`),
  `VERDICT_POLICY` (`data/verdict_policy.json`), `MAX_EVIDENCE = 8` (hard-coded, `config.py:92`).

Verdict rule summary (`verdict_rules.apply_verdict_rule_table`, lines ~586–898):
- A cited item with any `mismatch_slots` is skipped.
- Supporting citation is **blocked** if `weak_evidence`, missing `published_date`, ambiguous subject,
  quote lacks the place/date anchor (`quote_contains_claim_anchor`), or (non-person_status,
  open-domain event) `check_open_domain_anchors` on *quote + snippet with title removed* ≠ `what=match`.
- `supported` needs ≥ 1 non-COI `official_lgu`/`fact_checker` OR ≥ 2 **independent** sources
  (`count_independent_sources`; same `publisher_groups` value = one source). High-stakes: official or ≥ 2.
- `contradicted` needs ≥ 1 top-tier OR ≥ 2 independent contradicting sources.

---

## 3. Current implementation behavior (verified root causes)

Each was confirmed by running the code. Line numbers are approximate; search by function name.

| ID | Behavior | Location | Proof |
|---|---|---|---|
| R1 | `_normalize_person_name` strips honorifics and takes the **last token as surname**. "VP Sara" → surname `sara`; "Sara Duterte" → `duterte` → `_compare_subjects` returns `mismatch`. Used when `claim_type == person_status` (Gemini classified the VP Sara claim as person_status). | `services/slot_comparison.py` `_normalize_person_name` (~197), `_compare_subjects` (~533) | `_compare_subjects(subject="VP Sara")` vs "Sara Duterte", "VP Sara Duterte", "Vice President Sara Duterte" → all `mismatch` |
| R2 | `check_open_domain_anchors` builds `claim_ents` from `NAMED_ENTITIES_PATTERN` (matches the title `VP`) and requires each to appear in the article. Article says "Vice President"/"Sara Duterte" → `different_entity` → `what=mismatch, subject=mismatch`. The same function runs in `verdict_rules` on quote+snippet **without the title**, producing `quote_missing_anchor`. | `slot_comparison.py` `check_open_domain_anchors` step 3 (~698–716); `verdict_rules.py` (~705–717) | GMA headline "Sara Duterte, haharap bilang testigo sa kaniyang impeachment trial" → `different_entity` |
| R3 | `retrieve_evidence` slices `reranked[:settings.MAX_EVIDENCE]` in arrival order (rerank is off by default) → one publisher can fill the slots → the 2-independent rule is unreachable. | `services/retrieval.py` ~697–702 | 4/8 kept were philstar.com |
| R4 | Opposite outcome ("approved" vs "rejected") and different numbers return `what=mismatch` → `event_type` hard-drop **before** Gemini. Contradicting evidence never reaches the evaluator. | `slot_comparison.check_open_domain_anchors` steps 1–2 (~674–695), `_hard_mismatch_slots` (~858) | "Senate approved the rice tariff bill" vs "Senate rejected…" → `['event_type','subject']` dropped |
| R5 | `_MONTHS` contains `may`, `mar`, `set`, `ago`, `dis`; `TEMPORAL_PATTERN` contains `may`. Tagalog "may" (= there is/are) becomes the month May. | `claim_understanding.py` `_MONTHS` (~30), `resolve_temporal_expression` forms 5/6; `triage.py` `TEMPORAL_PATTERN` (~116) | "May 3 patay sa sunog sa Tondo" → `2026-05-03` |
| R6 | `compare_places` returns `contained` both when the article is broader *and* narrower than the claim. `contained` adds weak reason `broader_place_contained`, which blocks support. A Tacurong City article cannot support a "Central Mindanao" claim. | `services/gazetteer.py` `compare_places` (~291), `compare_places_with_fallback`; `slot_comparison.compare_article_slots` (~792) | — |
| R7 | Router creates `GeminiCallBudget(max_calls=2)`. Understanding uses 1, evaluation uses 1, so the validation retry in `evaluate_claim` (~387–392) can never run. Any ungrounded first answer → `unavailable`. | `api/router.py:336`, `claim_understanding.py:1210`, `evaluator.py:388` | `test_validation_retry_respects_two_call_gemini_budget` locks this in |
| R8 | `Citation.quote` `min_length=1`; `_quote_is_grounded` is plain substring → a 1-char quote is "grounded". Contradicting citations skip the anchor checks. | `evaluator.py` `Citation` (~62), `_quote_is_grounded` (~125); `verdict_rules.py` contradicting branch (~726) | `_quote_is_grounded("a", …)` → True |
| R9 | Eval data is synthetic and negative-heavy (8 of 33 verdict cases expect `supported`). `tests/fixtures/real-claims.jsonl` has 1 row with an **incompatible schema** (`expected` instead of `expected_verifiable`/`expected_verdict`); `compute_metrics` would `KeyError`. | `tests/fixtures/*.jsonl`, `scripts/evaluate_claims.py:124` | — |
| R10 | Triage false negatives: case-insensitive `who` makes "WHO says…" a QUESTION; `personally` makes a factual claim an OPINION; `un`/`da` match as entities. | `services/triage.py` | reproduced |

---

## 4. Required changes (summary)

1. **P0** Commit WIP; build a real-claim benchmark with the eval script's schema; record replays.
2. **P1.1** Alias-aware person identity resolution (fixes R1).
3. **P1.2** Titles/agency aliases; titles are not required entities (R2).
4. **P1.3** Relevance ranking + publisher-diverse selection before truncation; `MAX_EVIDENCE` → 10, configurable (R3).
5. **P1.4** New `conflict` status: contradicting details are kept and used as contradiction (R4).
6. **P1.5** Ambiguous month tokens require date context (R5).
7. **P2.1** Directional place containment (`narrower` counts as match) (R6).
8. **P2.2** Split weak reasons into blocking vs advisory.
9. **P2.3** Quote-anchor check accepts the anchor in quote **or** title/lead of the cited article (except high-stakes).
10. **P2.4** `person_status` only when a status predicate matches in code.
11. **P3** Low-anchor filter uses stopwords, cross-lingual hints and aliases; English canonical query and fact-check query.
12. **P4** Gemini budget 3; quote minimum length; contradicting quotes anchored; shared Gemini client.
13. **P5** Triage fixes + regenerated `rules.js`.
14. **P6** UX: checklist from qualifying evidence; re-verify sends only changed fields; `input_type` in response.

Implement in this order. P5–P6 are independent of P1–P4.

---

## 5. Exact files to modify

| File | Changes |
|---|---|
| `backend/services/entities.py` | **NEW**: title/agency aliases, person alias index, `normalize_entity`, `resolve_person`, `entity_matches` |
| `backend/data/officeholders.json` | Add top-level `"people"` alias table (keep existing `"entries"` untouched) |
| `backend/services/claim_understanding.py` | Month disambiguation; `subject_canonical`/`subject_tokens` fields; ground Gemini subject; person_status downgrade |
| `backend/services/slot_comparison.py` | `_compare_subjects` rewrite; `check_open_domain_anchors` entity step + `conflict`; `_hard_mismatch_slots`; weak-reason grading; use `entities.py` |
| `backend/services/gazetteer.py` | `compare_places` returns `narrower`/`broader` |
| `backend/services/retrieval.py` | `score_relevance`, `select_diverse`, use in `retrieve_evidence`; better `_filter_low_anchor_overlap`; `MAX_EVIDENCE` usage |
| `backend/services/verdict_rules.py` | Handle `conflict`; blocking-only weak reasons; quote/title anchor; contradicting anchor check; remove duplicate import |
| `backend/services/evaluator.py` | Citation min length; normalized grounding; use `gemini_client`; prompt alias note |
| `backend/services/gemini_client.py` | **NEW**: shared `generate_json(...)` |
| `backend/services/triage.py` | Case-sensitive acronyms; remove bare `may`; opinion marker tweaks; auxiliary-start question rule |
| `backend/api/router.py` | Budget 3; `_aggregate_slot_status` from qualifying evidence; map new statuses; add `input_type` to response |
| `backend/api/schemas.py` | `VerifyResponse.input_type: Optional[InputType] = None` |
| `backend/config.py` | `MAX_EVIDENCE = int(os.getenv("MAX_EVIDENCE", "10"))` |
| `backend/data/verdict_policy.json` | Add `"gemini_max_calls": 3`, `"max_per_publisher_group": 2` |
| `extension/shared/rules.js` | **Regenerate only** via `python -m scripts.generate_client_rules` (never hand-edit) |
| `extension/shared/claims.js` | Mirror any triage logic change that is not pure regex vocabulary |
| `extension/content/content.js` | Re-verify sends changed fields only; pass `input_type` |
| `backend/scripts/evaluate_claims.py` | Per-case drop diagnostics in result rows (optional, see P0.4) |
| `tests/fixtures/real-claims.jsonl` | Rebuild to ~60 rows in the synthetic schema |
| `backend/tests/test_*.py` | New/updated tests per step (Section 9) |
| `docs/verdict-rules.md`, `docs/ARCHITECTURE.md`, `docs/CHANGELOG-eval.md` | Update after behavior changes |

---

## 6. Step-by-step implementation instructions

### P0 — Safety net and benchmark

**P0.1** Commit the current working tree as-is (many core services are untracked). Message:
`chore: snapshot phase B-H pipeline before accuracy fixes`. Do not change code in this commit.

**P0.2** Rewrite `tests/fixtures/real-claims.jsonl` using **exactly** the schema in
`tests/fixtures/eval_synthetic.jsonl`:
```json
{"id":"real-sara-impeach-tl","split":"tuning","language":"taglish","category":"supported",
 "claim":"VP Sara haharap sa impeachment","expected_verifiable":true,
 "expected_verdict":"supported","relevant_urls":["https://www.gmanetwork.com/..."],
 "source_note":"GMA, Philstar, ABS-CBN 2026-11-27..30"}
```
Buckets (≈60): 15 true EN headlines, 10 true Filipino/Taglish headlines, 15 published debunks
(VERA Files/Tsek.ph/AFP, ≤ 2 years old) with `expected_verdict:"contradicted"`, 10 altered true
claims (wrong number/place/date/outcome; expected `contradicted` if a source contradicts the detail,
else `insufficient_evidence`), 10 unreported claims (`insufficient_evidence`). Include:
"VP Sara haharap sa impeachment", "Midwife slain, nurse injured in gun attacks in Central Mindanao",
alias variants (PBBM, Sen. …), a "May N patay sa …" claim, an opposite-outcome claim.
About one-third `"split":"held_out"`. **Ask the project owner to supply/approve the claims and
labels; do not invent current events.** If the owner is unavailable, create the file with the 2
known cases plus clearly marked TODO placeholders and stop P0.2 there.

**P0.3** Record replays once (live; costs Tavily/Gemini quota; needs owner OK):
```powershell
cd backend
& ..\.venv\Scripts\python.exe -m scripts.evaluate_claims ..\tests\fixtures\real-claims.jsonl --dataset-kind real --mode live --split all --record-replay ..\tests\fixtures\replays\real-2026-11.json --output ..\test-results\real-baseline-live.json
```
Subsequent runs: `--mode replay --replay ..\tests\fixtures\replays\real-2026-11.json`.
Replay matches by request fingerprint (`_request_fingerprint`); any step that changes Tavily
queries or Gemini payloads causes replay misses → re-record and keep both outputs.

**P0.4** (optional, recommended) In `evaluate_claims.py` result rows, add `discarded` (id + reason)
and `closest_matches[*].why_not_qualifying` so failures are diagnosable per case.

### P1.1 — Person identity resolution (R1)

1. In `data/officeholders.json` add (do not modify `"entries"`):
   ```json
   "people": {
     "sara_duterte":   {"canonical": "Sara Duterte", "given": ["sara", "inday"], "surname": "duterte",
                        "aliases": ["VP Sara", "Inday Sara", "Sara Duterte-Carpio", "Sara Z. Duterte",
                                    "Vice President Duterte", "VP Duterte", "Vice President Sara Duterte"]},
     "ferdinand_marcos_jr": {"canonical": "Ferdinand Marcos Jr.", "given": ["ferdinand", "bongbong"],
                        "surname": "marcos", "suffix": "jr",
                        "aliases": ["BBM", "PBBM", "Bongbong Marcos", "President Marcos", "Marcos Jr."]},
     "rodrigo_duterte": {"canonical": "Rodrigo Duterte", "given": ["rodrigo", "rody", "digong"],
                        "surname": "duterte", "aliases": ["Digong", "PRRD", "former President Duterte"]}
   }
   ```
   Get the owner to confirm the list; add others as the benchmark requires.
2. Create `services/entities.py`:
   - `TITLE_ALIASES: dict[str, str]` mapping lowercased variants → canonical title:
     `vp, vice president, bise presidente, vice-president → "vice president"`;
     `pres, pres., president, pangulo, pangulong, presidente → "president"`;
     `sen, sen., senator, senador → "senator"`; `sec, sec., secretary, kalihim → "secretary"`;
     `gov, gov., governor, gobernador → "governor"`; `rep, rep., cong, cong., congressman,
     representative → "representative"`; `mayor, alkalde → "mayor"`.
   - `AGENCY_ALIASES`: `doh ↔ department of health`, `deped ↔ department of education`,
     `dswd ↔ department of social welfare and development`, `dpwh`, `dilg`, `comelec ↔ commission on
     elections`, `pnp ↔ philippine national police`, `afp ↔ armed forces of the philippines`,
     `bsp ↔ bangko sentral ng pilipinas`, `da ↔ department of agriculture`, `who ↔ world health
     organization`, `un ↔ united nations`. Canonical key = acronym.
   - `strip_titles(text) -> str` (removes title tokens using `TITLE_ALIASES`, case-insensitive, word-bounded).
   - `resolve_person(text) -> dict | None`: normalize (casefold, strip accents, strip titles and
     punctuation); match against every `people[*].aliases` + `canonical` (normalized) as whole-phrase
     containment; return `{"id","canonical","given","surname","suffix"}` or None. Prefer the longest alias.
   - `person_tokens(text) -> set[str]`: tokens after `strip_titles`, excluding `jr/sr/ii/iii/iv`.
   - `entity_matches(entity: str, article_text: str) -> bool`: true if the entity, any alias of its
     canonical agency/title, or (for persons) `resolve_person` of the article text yields the same id.
   - Load `settings.OFFICEHOLDERS.get("people", {})` lazily with `functools.lru_cache`.
3. `ClaimUnderstanding`: add optional fields **with defaults** (model is `extra="forbid"`):
   `subject_canonical: str = ""`, `subject_person_id: str = ""`. Do **not** add them to
   `GeminiClaimSchema` (that schema is sent to Gemini).
   Populate in `deterministic_understand`, `_merge_gemini_and_deterministic` and
   `apply_assumption_overrides` via `resolve_person(subject + " " + claim)`.
   If a person resolves and there is no subject assumption, append
   `ClaimAssumption(field="subject", raw=subject, resolved=canonical, ambiguous=False, note="Resolved alias.")`.
4. In `_merge_gemini_and_deterministic`, ground `parsed.subject`: accept it only if at least one of its
   tokens (≥ 3 chars, titles stripped) appears in the claim **or** `resolve_person(parsed.subject)`
   equals `resolve_person(claim)`. Otherwise use `det.subject`.
5. Rewrite `slot_comparison._compare_subjects(understanding, extracted)`:
   ```text
   if claim_type != person_status: return "not_applicable"     (unchanged)
   if no claim subject: "not_applicable"; if article subject unknown: "unknown"   (unchanged)
   c_id = understanding.subject_person_id or resolve_person(claim_subject).id
   a_id = resolve_person(article_subject).id
   if c_id and a_id: return "match" if c_id == a_id else "mismatch"
   c_tok, a_tok = person_tokens(claim), person_tokens(article)
   c_suf/a_suf: keep the existing Jr./Sr. conflict → "mismatch"
   if c_tok and c_tok <= a_tok: return "match"          # "Sara" ⊂ {"sara","duterte"}
   if a_tok and a_tok <= c_tok: return "partial"
   if c_tok & a_tok:
        # share a token but disagree on another given/surname token
        return "mismatch" if (len(c_tok) >= 2 and len(a_tok) >= 2 and surname-position tokens equal
                                and first tokens differ) else "partial"
   return "mismatch" if (len(c_tok) >= 2 and len(a_tok) >= 2) else "unknown"
   ```
   Keep the existing ambiguous-surname branch (bare "Marcos"): when `subject_ambiguous`, keep
   current behavior (`partial`/first-name check) — tests in `test_slot_comparison.py` cover it.
6. `_hard_mismatch_slots`: keep `subject` as a hard drop only when both sides resolved to different
   person ids **or** the comparison is `mismatch` from two ≥ 2-token names. Otherwise downgrade to
   `unknown` and add `subject_unknown` to weak reasons.

### P1.2 — Titles and agency aliases in open-domain matching (R2)

In `check_open_domain_anchors`:
1. After building `claim_ents = _extract_open_entities(claim_text, subject=...)`, drop entries whose
   normalized form is a pure title (in `TITLE_ALIASES`).
2. Replace the inner test `ent_low in art_low or _words_match_open(...)` with
   `entity_matches(ent, article_text)` (alias-aware; keep `_words_match_open` as a fallback).
3. Return `different_entity` mismatch **only if** the article contains a conflicting entity of the
   same kind: a different resolved person (`resolve_person` ids differ) or a different agency
   acronym. If an entity is merely absent → `{"what":"unknown","subject":"unknown","reason":"missing_entity"}`.
4. When the claim subject resolves to a person and the article resolves to the same id, set
   `subj_status = "match"` and append the canonical name to `matched_anchors`.

In `verdict_rules.apply_verdict_rule_table` (open-domain branch for supporting citations, ~705–717):
build `quote_or_snippet` from `quote + title + snippet` (currently the title is blanked:
`{**item, "title": "", "snippet": quote_or_snippet}` → pass `{**item, "snippet": f"{quote} {item['snippet']}"}`).

Remove the duplicate `from services.slot_comparison import classify_event_type` (line ~16).

### P1.3 — Ranking and diversity before truncation (R3)

In `services/retrieval.py`:
1. `config.py`: `self.MAX_EVIDENCE = int(os.getenv("MAX_EVIDENCE", "10"))`.
2. Add `score_relevance(item, claim, understanding) -> float`:
   - anchor tokens = same token set as `_filter_low_anchor_overlap` (move token building into a helper
     `_anchor_tokens(claim, understanding)` and reuse it);
   - `hits_title*2 + hits_snippet` normalized by `len(anchor_tokens)`;
   - `+1.0` if `entities.resolve_person` of title+snippet equals `understanding.subject_person_id`;
   - `+0.5` if `understanding.slots.where` appears verbatim (casefold) in title+snippet;
   - freshness: if `understanding.resolved_date` is a day date and `published_date` known:
     `+0.5` if `|Δdays| <= 3`; if undated claim: `+0.5` if published within 14 days of today;
   - `+0.3` for `source_tier in {fact_checker, official_lgu}`.
   Store as `item["relevance_score"]` (round 4).
3. Add `select_diverse(items, k, max_per_group) -> list[dict]`:
   - sort by `(match_method == "exact", semantic_score or 0, relevance_score)` descending;
   - first pass: take items while `count[publisher_group_for_url(url)] < max_per_group`
     (import `publisher_group_for_url` from `verdict_rules` — **watch for circular imports**:
     `verdict_rules` imports `slot_comparison` → `claim_understanding`; `retrieval` imports
     `claim_understanding`. If a cycle appears, move `publisher_group_for_url` and `_host_from_url`
     into `entities.py` and re-export from `verdict_rules`);
   - guarantee: if any `fact_checker`/`official_lgu` item exists, at least one is included;
   - second pass: fill remaining slots in score order.
   - `local_archive` items are never dropped in favor of web items.
4. In `retrieve_evidence` replace `selected = reranked[:settings.MAX_EVIDENCE]` with
   `selected = select_diverse(reranked, settings.MAX_EVIDENCE, policy.get("max_per_publisher_group", 2))`,
   after computing `score_relevance` for each item in `relevant`.
5. Keep the id renaming (`archive_id`, `S{index}`) exactly as is, after selection.

### P1.4 — Keep contradicting details (R4)

1. `check_open_domain_anchors`: the three early returns for `opposite_outcome`,
   `opposite_outcome_slain_vs_injured` and `conflicting_number` return
   `{"what": "conflict", "subject": <unknown unless entity mismatch>, "reason": <same>, "matched_anchors": [...]}`.
   **Compute entity/subject matching (step 3) before deciding**: only emit `conflict` if the
   subject/entities do not mismatch; if they mismatch, keep the current `mismatch`.
2. `compare_article_slots`: `event_status` may now be `conflict`. Add `"conflict_reason": od["reason"]`
   to the returned dict when it is `conflict`. Do not add `conflict` to `mismatch_slots`.
   Add weak reason `conflicting_detail`.
3. `_hard_mismatch_slots`: unchanged logic, but `conflict` is not `mismatch`, so the item is kept.
4. `verdict_rules`:
   - supporting citation on a comp with `event_type == "conflict"` → blocked, `_add_why(eid, "conflicting_detail")`.
   - contradicting citation: qualifies as before (still subject to staleness/missing date). Add
     `rule_reasons.append(f"{eid}:conflict_contradiction:{comp['conflict_reason']}")`.
5. `router._aggregate_slot_status`: treat `conflict` as `mismatch` for the public `SlotOutcomeItem`
   (schema `Literal` is unchanged).
6. Evaluator prompt (`SYSTEM_PROMPT`): add one line — "If an article reports a different outcome
   or number for the same event, cite it as contradicting."

### P1.5 — Ambiguous month tokens (R5)

In `claim_understanding.py`:
1. Define `_AMBIGUOUS_MONTH_TOKENS = {"may", "mar", "set", "ago", "dis"}` and
   `_TAGALOG_FUNCTION_WORDS = {"ng","sa","na","ang","mga","si","ni","ay","patay","sugatan","nasawi","raw","daw"}`.
2. Add `_month_token_ok(match, text) -> bool` used by forms 1c, 2, 3, 5, 6, 8 and
   `parse_date_range_and_recurrence` forms 1–4. For a month token in `_AMBIGUOUS_MONTH_TOKENS`
   (compare `.lower().rstrip(".")`):
   - OK if an explicit 4-digit year is part of the same match (forms 2, 3, 4), or
   - OK if preceded within 2 tokens by `noong|nitong|buwan ng|month of|on|in|since|until|hanggang|simula`, or
   - OK if the token is capitalized **and** none of the next 3 tokens is in `_TAGALOG_FUNCTION_WORDS`;
   - otherwise reject and continue to the next pattern (use `re.finditer` instead of `re.search`
     where a later valid match could exist).
3. `triage.py`: in `TEMPORAL_PATTERN` replace bare `may` with `may(?=\s+\d{1,2},?\s+(?:19|20)\d\d)`
   (keep `mayo`). The JS mirror uses `new RegExp(pattern, 'i')`; lookahead is JS-compatible.
4. Run `python -m scripts.generate_client_rules` and commit the regenerated `extension/shared/rules.js`
   (CI checks `git diff --exit-code` on it).

### P2.1 — Directional place containment (R6)

1. `gazetteer.compare_places`: when `is_broader(c, a)` (claim broader, article narrower) return
   `{"status": "narrower", ...}`; when `is_broader(a, c)` return `"broader"`. In
   `compare_places_with_fallback`, map the informal-region branches the same way:
   claim informal region containing article place → `narrower`; article informal region containing
   claim place → `broader`. Compound-place logic: treat `narrower` like `match`, `broader` like `contained`.
2. `slot_comparison.compare_article_slots`: `narrower` → `place_status = "match"`;
   `broader` → `place_status = "contained"` (existing weak reason `broader_place_contained`).
3. Search the codebase for every consumer of `compare_places*` status strings
   (`grep -rn "contained" backend/services backend/api`) and update.

### P2.2 — Blocking vs advisory weak reasons

In `compare_article_slots` produce `weak_reasons` (all, unchanged names) **and**
`blocking_reasons` (subset). Blocking when:
- `announced_vs_happened`; `conflicting_detail`;
- `broader_place_contained` and the claim's `where` resolves to `city_mun` or `province` level;
- `date_unknown` and `understanding.date_precision == "day"`;
- `subject_partial` / `subject_unknown` when `claim_type == person_status`;
- `event_unknown` **unless** the open-domain result was `match` or `matched_anchors` has ≥ 2 content words.
Advisory otherwise (`place_unknown` when claim `where` appears verbatim in title/snippet, `subject_unknown`
for non-person claims, etc.). Set `weak_evidence = bool(blocking_reasons)`.
For high-stakes claims (`verdict_rules.is_high_stakes_claim`) treat **all** weak reasons as blocking —
implement this in `verdict_rules` (it has the high-stakes flag): use `comp["weak_reasons"]` when
high-stakes, else `comp.get("blocking_reasons", comp["weak_reasons"])`.
Keep `_hard_mismatch_slots` updating both lists consistently.

### P2.3 — Quote anchor scope

`verdict_rules.quote_contains_claim_anchor(quote, understanding, claim_text, item=None, high_stakes=False)`:
if `item` is given and not `high_stakes`, test anchors against
`quote + " " + item["title"] + " " + item["snippet"][:600]`. Update the single call site.

### P2.4 — person_status only for status predicates

In `_merge_gemini_and_deterministic`, after parsing: if `parsed.claim_type == PERSON_STATUS` and
`STATUS_PREDICATES_PATTERN.search(STATUS_IDIOM_PATTERN.sub(" ", claim))` is None → use
`det.claim_type` if it is not PERSON_STATUS else `ClaimType.EVENT`; call
`record_validation_rejection("claim_type_override")` (add the stage to `budget._COUNTER_STAGES`).
Opposite queries: only keep for PERSON_STATUS.

### P3 — Retrieval quality

1. `_filter_low_anchor_overlap`: build anchors via `_anchor_tokens`, excluding
   `_ANCHOR_STOPWORDS ∪ slot_comparison._OD_STOPWORDS ∪ {"may","raw","daw","umano","yung","ito","nasa"}`
   and title tokens. Count a hit if the token, its `_CROSS_LINGUAL_HINTS` translation, a synonym from
   `_OD_SYNONYM_GROUPS`, or an `entities` alias appears. Keep the PDF and place-hit rules.
2. `_build_queries` / merge: for non-English claims add one English query
   `"{subject_canonical or subject} {translated predicate/hints} {where} {date_part}"`.
3. `web_search`: always add a fact-checker-scoped query
   (`include_domains = SOURCE_TIERS["fact_checker"]`, topic `general`, query = `queries[0]`) when
   fewer than 4 specs exist. Keep the total ≤ 4 Tavily search calls per claim.
4. Re-record replays after this step.

### P4 — LLM reliability

1. `data/verdict_policy.json`: `"gemini_max_calls": 3`. `router.py`: `GeminiCallBudget(max_calls=int(policy.get("gemini_max_calls", 3)))`.
2. Update `tests/test_evaluator.py::test_validation_retry_respects_two_call_gemini_budget` to assert
   that with 1 call pre-consumed and max 3, the retry **does** happen (2 model calls), and add a
   test that with max 2 and 1 pre-consumed it still returns `unavailable`.
3. `evaluator.Citation.quote`: `min_length=12`; in `validate_assessment` also reject quotes with
   < 3 words (`verbatim_quote` stage). `_quote_is_grounded`: compare after collapsing whitespace
   (`" ".join(s.split())`) on both sides, in addition to the current variants.
4. `verdict_rules` contradicting branch: before appending to `qualifying_contradict`, require
   subject not `mismatch` and (non-person_status) `check_open_domain_anchors(...)["what"] in {"match","conflict"}`
   on quote+title+snippet; else `_add_why(eid, "quote_missing_anchor")` and skip.
5. Create `services/gemini_client.py`:
   ```python
   async def generate_json(system: str, payload: dict, schema: dict, *, timeout: float | None = None) -> str
   ```
   (POST `.../models/{settings.LLM_MODEL}:generateContent`, header `x-goog-api-key`,
   `temperature 0`, `responseMimeType application/json`, `responseJsonSchema schema`, one retry on
   500/502/503/504 after 0.5 s, `raise_for_status`, join non-`thought` parts). Replace the three copies in
   `claim_understanding._gemini_understand`, `slot_comparison.extract_article_slots_batch`,
   `evaluator.model_assessment`. Keep each caller's exception handling. **Tests monkeypatch
   `httpx.AsyncClient` and `evaluator.model_assessment`; keep those names/entry points working.**
6. `SYSTEM_PROMPT` (evaluator): add "Claims may be Filipino or Taglish. Titles and nicknames refer to
   the same person (e.g. 'VP Sara' = Vice President Sara Duterte)."

### P5 — Triage (R10)

In `triage.py`:
- Remove `who|un|da|vp` from the case-insensitive `NAMED_ENTITIES_PATTERN`; add a separate
  case-sensitive `ACRONYM_ENTITIES_PATTERN = re.compile(r"\b(?:WHO|UN|DA|VP|PNP|AFP|DOH|DepEd|DSWD|...)\b")`
  and use `entities_match = NAMED_ENTITIES_PATTERN.search(text) or ACRONYM_ENTITIES_PATTERN.search(text)`.
  The generator exports every `*_PATTERN`; `claims.js` must add `find('ACRONYM_ENTITIES_PATTERN', text, '')`
  (empty flags = case-sensitive) wherever `entity` is computed.
- Question starter: skip when the first word is all-caps (acronym), e.g. "WHO says…".
- Opinion: remove `personally`, `the best`, `the worst` from `OPINION_MARKERS_PATTERN`.
- After the existing question rule: claims starting with `has|have|did|does|is|are|was|were` followed
  by an entity and **no** terminal period are still questions (`Has the DOH confirmed 5 new cases`).
  Implement in both Python and `claims.js`.
- Regenerate `rules.js`; extend `tests/test_client_parity.py` and `tests/extension.test.cjs`.

### P6 — UX

- `schemas.VerifyResponse`: `input_type: Optional[InputType] = None`; router sets it from the request
  (both triage-rejected and completed paths).
- `router._aggregate_slot_status`: compute from items whose ids are in the rule table's
  `qualifying_support_ids + qualifying_contradict_ids` (return them from `evaluate_claim` via
  `rule_res`); fall back to current behavior when none qualify, but never report `match` for a slot
  that blocked every cited item.
- `content.js` re-verify form: remember initial field values; send only fields whose trimmed value
  differs from the initial value; use `result.input_type || "text"`.

---

## 7. Database / schema changes

- **SQLite: none required.** Do not change `evidence` / `evidence_fts` tables.
- **API response (additive only):** `VerifyResponse.input_type` (optional). No field removed/renamed.
  `SlotOutcomeItem.status` Literal stays `match|mismatch|contained|unknown|partial` — internal
  statuses `conflict`, `narrower`, `broader` must be mapped before building the response.
- **Pydantic internal:** `ClaimUnderstanding.subject_canonical`, `subject_person_id` (defaults `""`).
  Do not change `GeminiClaimSchema`, `ProviderAssessment`, `BatchArticleSlotsSchema` field sets
  (they are sent to Gemini as JSON schemas).
- **Config JSON:** `officeholders.json` new top-level `people`; `verdict_policy.json` new keys
  `gemini_max_calls`, `max_per_publisher_group`. Code must default if keys are absent.
- **Env:** `MAX_EVIDENCE` (default 10). Add it to `backend/.env.example` (never edit `backend/.env`).

---

## 8. Validation rules and edge cases

Person/subject:
- "VP Sara" ≡ "Sara Duterte" ≡ "Vice President Sara Duterte" ≡ "VP Duterte" → match.
- "VP Sara" vs "Rodrigo Duterte" → mismatch (different person ids).
- "Marcos Jr." vs "Marcos Sr." → mismatch (suffix). Bare "Marcos" → existing ambiguity flow unchanged.
- A name not in the alias table: token-subset logic; two different 2-token names → mismatch;
  one-token vs two-token sharing the token → match.
- Place names that look like person names ("San Mateo", "Quezon City") must not resolve as persons
  (existing `resolve_place` guard in `_extract_subject_span` stays).

Entities/titles:
- Title-only entity never causes a mismatch. "DOH" ≡ "Department of Health"; "DOH" vs "DepEd" article → mismatch.

Conflicts:
- Opposite outcome/number with **matching** subject/place → `conflict` → contradiction-eligible.
- Opposite outcome with a **different** subject → still `mismatch` (dropped).
- Claim without numbers, article with numbers → unaffected.
- Years are excluded from number comparison (existing `_extract_non_year_numbers`).

Dates:
- "May 3 patay sa sunog sa Tondo" → no resolved date. "May 3, 2026" → 2026-05-03.
  "noong May 3" → May 3. "Mayo 3" → May 3. "set 5 na" → no date. "Set. 5, 2026" → 2026-09-05.
- Different **year** stays a hard drop; same-year different-day remains as today (hard drop only for
  explicit article-text dates).

Places:
- Claim "Central Mindanao" + article "Tacurong City" → `narrower` → match.
- Claim "Bacoor" + article "Philippines" → `broader` → contained (weak, blocking).
- Ambiguous names ("San Jose") stay `unknown`.

Selection:
- 6 Philstar + 2 GMA + 1 VERA Files + 1 ABS-CBN → ≤ 2 Philstar in first pass, VERA Files included.
- Fewer items than `MAX_EVIDENCE` → all kept. Exact archive matches always kept.

LLM:
- Quotes < 12 chars or < 3 words → `verbatim_quote` rejection → retry (budget 3) → `unavailable` if still invalid.
- Model output never contains `unavailable`; `unavailable` results are never archived.

Triage:
- "WHO says vaccines cause autism in children" → verifiable. "Has the DOH confirmed 5 new cases" → QUESTION.
- "The president personally signed the new law" → verifiable.
- "Un yung bagong presyo ng bigas" → not FACTUAL via `un` (may be borderline by length).

---

## 9. Testing requirements

Run after every step (from `backend/`):
```powershell
& ..\.venv\Scripts\python.exe -m pytest tests -q
cd ..; node --test tests/extension.test.cjs; cd backend
& ..\.venv\Scripts\python.exe -m scripts.generate_client_rules; git diff --exit-code -- ../extension/shared/rules.js
& ..\.venv\Scripts\python.exe -m scripts.evaluate_claims --mode mock --split both --output ..\test-results\step-synthetic.json
& ..\.venv\Scripts\python.exe -m scripts.evaluate_claims ..\tests\fixtures\real-claims.jsonl --dataset-kind real --mode replay --replay ..\tests\fixtures\replays\real-2026-11.json --split all --output ..\test-results\step-real.json
```
Baseline at time of writing: **283 pytest passed, 13 node tests passed**. All must stay green
(update a test only when this plan explicitly changes the contract — R7 budget test, and any test
asserting the old person-name or `contained` semantics; document each change in the commit message).

New tests (minimum):
- `test_entities.py` (new): title stripping, `resolve_person` aliases, agency aliases, unknown names.
- `test_slot_comparison.py`: every Person/Entity/Conflict/Place case in Section 8; a fixture built
  from the exact GMA/Philstar titles in Section 1.
- `test_claim_understanding.py`: month cases; Gemini subject grounding; person_status downgrade;
  `subject_canonical` populated.
- `test_retrieval.py`: `score_relevance` ordering; `select_diverse` group cap and top-tier guarantee.
- `test_verdict_rules.py`: conflict → contradicted (2 independent / 1 fact-checker); supporting on
  conflict blocked; advisory weak reason does not block; high-stakes treats all weak reasons as blocking;
  quote anchor found in title passes (non-high-stakes) and fails (high-stakes).
- `test_evaluator.py`: budget-3 retry; short-quote rejection; contradicting quote anchor.
- `test_regressions.py`: end-to-end (mocked Tavily/Gemini via `httpx.MockTransport`, pattern already
  used in `scripts/evaluate_claims.py`) for "VP Sara haharap sa impeachment" with 3 independent
  outlets → `supported`; and "Senate approved the rice tariff bill" with 2 "rejected" articles → `contradicted`.
- `test_triage.py` + `test_client_parity.py` + `tests/extension.test.cjs`: Section 8 triage cases.

Tests must never call real providers (conftest already blanks keys and isolates the archive).

---

## 10. Acceptance criteria

1. All existing and new tests pass; `rules.js` regenerated with no diff.
2. Synthetic mock eval (`--split both`): `false_supported_rate` not higher than the pre-change
   baseline (`test-results/eval-live-fixes-mock.json`), and ≤ 3%.
3. Real benchmark (replay, held-out split):
   - supported recall on `expected_verdict == supported` ≥ 75%;
   - contradicted recall on `expected_verdict == contradicted` ≥ 70%;
   - false `supported` ≤ 3%; false `contradicted` on true claims ≤ 3%;
   - `unavailable` ≤ 5% (live run); p90 latency ≤ 30 s (live run).
4. "VP Sara haharap sa impeachment" → `supported` in a live run on the same day as the replay
   (requires owner OK for quota), with ≥ 2 distinct publisher groups among supporting evidence.
5. No citation in any eval output references an id not in the evidence list; no URL in explanations.
6. `docs/verdict-rules.md` and `docs/CHANGELOG-eval.md` updated with the new rules and metrics.

If targets in (3) are missed after P1–P4, stop and report per-case diagnostics to the owner rather
than loosening independence or high-stakes rules.

---

## 11. Constraints — things that must NOT be changed

- **Do not** relax the high-stakes rules (official source or ≥ 2 independent) or the polarity
  downgrade in `evaluator.evaluate_claim`.
- **Do not** relax "≥ 1 top-tier or ≥ 2 independent" for ordinary support, publisher grouping in
  `sources.json`, or the COI rule. Owner decisions pending (single `gov.ph` page sufficiency;
  national + regional outlet counting) — do not implement them.
- **Do not** let the model decide the final verdict; `apply_verdict_rule_table` remains authoritative.
- **Do not** archive or cache `unavailable` results; do not wire `Archive.cache_verification` in this task.
- **Do not** send image data to the backend; OCR stays local in the offscreen document.
- **Do not** put API keys in the extension or tracked files; never edit or print `backend/.env`.
- **Do not** hand-edit `extension/shared/rules.js`.
- **Do not** change the SQLite schema, the `/api/v1/verifications` polling contract, the
  `VerifyRequest` fields, or remove any `VerifyResponse` field.
- **Do not** change Gemini-facing schemas' fields (`GeminiClaimSchema`, `ProviderAssessment`,
  `BatchArticleSlotsSchema`) beyond what is stated.
- **Do not** log claim text, article text or provider bodies (existing counters store labels only).
- **Do not** call Tavily/Gemini live (P0.3, acceptance 4) without the project owner's approval — it
  spends their quota.
- **Do not** invent benchmark claims about current events or their labels; the owner supplies or approves them.
- Keep Python 3.10 compatibility (CI matrix 3.10/3.12) and the existing dependency set
  (`backend/requirements.txt`); no new runtime dependencies.
- Keep changes in small commits per step (P0.1, P1.1, …) with tests in the same commit.
