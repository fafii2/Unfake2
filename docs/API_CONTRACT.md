# UnFake API Contract

## Version: v1

Implementation version: 0.5.0. See [IMPLEMENTATION.md](IMPLEMENTATION.md) for provider setup
and privacy. With empty keys, the backend uses reviewed exact archive matches; related
sources alone never establish a verdict. No example citations or placeholder responses remain.

**Base URL:** `http://127.0.0.1:8001/api/v1`

---

## Endpoints

### `POST /verifications` and `GET /verifications/{id}`

The extension uses these endpoints for live checks. POST accepts the same validated
body as `/verify` and immediately returns HTTP 202 with `{"id":"<32 hex characters>",
"status":"pending"}`. The backend completes the pipeline with a 75-second deadline.
The extension polls GET once per second using requests with a 10-second timeout,
keeping each browser fetch below the service-worker limit.

GET returns `pending`, or `{"id":"...","status":"completed","result":{...}}` where
`result` has the standard verification response below. The outer completed state can
contain an inner `triage_rejected` response. Failures use `status: "error"` and a
sanitized `error` string. Unknown, expired, or pre-restart IDs return HTTP 404.

Jobs live in memory for up to ten minutes. At most 32 are retained; completed jobs
can be evicted when capacity is reached. If all 32 are pending, POST returns 429.
Use one backend worker for this local application so polls reach the same job store.

### `GET /health` and `POST /readiness`

Health reports configuration flags and the most recent `live_check`, if any. It
does not call paid providers. POST readiness explicitly tests live search and model
evaluation and caches the result for five minutes. `ready` is true only if both
checks return `status: "ok"`; sanitized HTTP statuses identify provider failures.
No credentials or provider error bodies are included.

### `POST /verify`

Submit a factual claim for evidence-based verification.

#### Request Body

```json
{
  "claim": "string (required, 1–5000 chars)",
  "input_type": "text | image_ocr"
}
```

| Field | Type | Required | Description |
|---|---|---|---|
| `claim` | `string` | Yes | The factual statement to verify. Whitespace is trimmed. |
| `input_type` | `string` | Yes | How the claim was captured. One of: `text`, `image_ocr`. |
| `claim_interpretation_override` | `string` | No | Up to 300 characters: the user's corrected "Checked as" statement. Used instead of the model's rewrite. |
| `page_context` | `object` | No | Page the text was selected on. Honored only for trusted news sites (an untrusted `url` is dropped, not rejected): `url`, `title`, `site_name`, `published_time`, `selection_in_article`. |

#### Successful Response (200)

Responses also include `warnings` (availability/coverage notices), `timings` (stage
milliseconds), `evaluation_method` (`gemini`, `exact_archive_match`, `insufficient`, or `none`),
and `confidence_kind` (`unavailable` or `calibrated_reliability`). Each evidence item has a
request-scoped `id` such as `S1`; explanation citations refer to those IDs. Source URLs are
validated HTTP/HTTPS URLs. `confidence` is null until a matching empirical calibration
artifact is configured; OCR recognition confidence is a separate client-side value.

```json
{
  "status": "completed",
  "verdict": "supported",
  "explanation": "The claim is supported by...",
  "confidence": null,
  "triage": {
    "is_verifiable": true,
    "reason": "Claim contains a factual assertion."
  },
  "evidence": [
    {
      "title": "Article title",
      "source_url": "https://...",
      "publisher": "Publisher Name",
      "published_date": "2025-01-15",
      "snippet": "Relevant excerpt...",
      "relevance": "supporting",
      "source_type": "local_archive"
    }
  ],
  "original_claim": "The submitted claim text",
  "processing_time_ms": 1250
}
```

#### Status Values

| Status | Meaning |
|---|---|
| `completed` | Full verification pipeline executed successfully. |
| `triage_rejected` | Claim was classified as non-verifiable. |
| `error` | Processing failed. |

#### Verdict Values

| Verdict | Meaning |
|---|---|
| `supported` | Available evidence supports the claim. |
| `contradicted` | Available evidence contradicts the claim. |
| `mixed` | Evidence is conflicting or disputed. |
| `insufficient_evidence` | Not enough evidence found. |
| `reported` | The text matches a report published by one trusted outlet (headline match). It shows the statement was published, not that every detail is true. Set only by code. Configurable: `HEADLINE_MATCH_VERDICT=supported` shows it as `supported`. |
| `null` | Verdict not applicable (e.g., triage rejected). |

#### Interpretation (`interpreted_claim`, `claim_kind`, `interpretation_source`)

The clear restatement the claim was checked as, its kind (`event`, `ongoing_state`, `scheduled_announcement`,
`person_status`, `statistic`, `quote`, `policy`) and where it came from (`gemini`, `deterministic`, `original`, `user`).

#### Headline match (`headline_match`)

When the text matches a headline published by a trusted outlet, `evaluation_method` is
`headline_match_page`, `headline_match_index` or `headline_match_search` and the response carries:

| Field | Meaning |
|---|---|
| `kind` | `exact`, `near`, `paraphrase` (verdict `reported`/`supported`); `old` (real but older than 30 days); `altered` (a published headline differs in one detail; verdict `contradicted`); `fact_check` (a fact-checker rated it false/misleading; verdict `contradicted`). |
| `matched_title`, `matched_url`, `publisher`, `published_date`, `source_tier` | The published report. |
| `differences[]` | For `altered`: `{field, claim_value, published_value}` with `field` one of `number`, `person`, `outcome`, `negation`, `date`, `place`. |
| `also_reported_by[]` | Other independent outlets with a matching headline (2+ independent outlets give verdict `supported`). |
| `via` | `page` (selection inside the article being read), `index` (local RSS headline index), `search` (one targeted live search). |

A non-matching request falls through to the normal pipeline, unchanged. `GET /health` also returns
`build` (`version`, `started_at`) and `headline_index` (`total`, `newest_published`, `by_publisher`,
`last_refresh_at`, `failed_feeds`).

#### Evidence Relevance Values

| Relevance | Meaning |
|---|---|
| `supporting` | Evidence supports the claim. |
| `contradicting` | Evidence contradicts the claim. |
| `contextual` | Related but neither supports nor contradicts. |

#### Evidence Source Types

| Type | Meaning |
|---|---|
| `local_archive` | From the local fact-check database. |
| `web_search` | From live web search. |

#### Error Responses

| Code | HTTP | Meaning |
|---|---|---|
| `EMPTY_CLAIM` | 422 | Claim text is empty or whitespace. |
| `CLAIM_TOO_LONG` | 422 | Claim exceeds 5000 characters. |
| `INVALID_INPUT_TYPE` | 422 | Unrecognized input type. |
| `PROCESSING_TIMEOUT` | 504 | Backend took too long. |
| `INTERNAL_ERROR` | 500 | Unexpected server error. |

```json
{
  "status": "error",
  "error_code": "EMPTY_CLAIM",
  "message": "Claim must not be empty or whitespace-only."
}
```

---

### `GET /`

The root route is at `http://127.0.0.1:8001/`. The prefixed health route
`GET /api/v1/health` additionally reports booleans for configured live-search/evaluation
providers, the configured evaluation model (`evaluation_model`), and the selected
embedding provider. These are configuration indicators, not live connectivity tests.
It never returns keys.

Health check endpoint.

```json
{
  "service": "unfake-api",
  "version": "0.1.0",
  "status": "running"
}
```

---

## Versioning

All endpoints are prefixed with `/api/v1/`. Breaking changes will use a new version prefix.

## CORS

The backend allows requests from:
- Chrome extension origins (`chrome-extension://<id>`)
- `http://localhost:3000` (development)

## Rate Limits

No rate limiting in Milestone 1. Will be added as needed.
