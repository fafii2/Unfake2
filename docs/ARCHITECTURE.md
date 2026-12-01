# UnFake — Architecture

## Current v0.5.0 flow (headline match first)

```
selection / paste -> (trusted news site only) page context: address, headline, time, selection-in-article
  -> POST /api/v1/verifications -> normalize + triage
  -> HEADLINE MATCH: page article | local headline index (RSS, refreshed every 15 min) | one live search
       strict matcher: wording + numbers + people + outcome + negation + dates + places + fact-check ratings
       decisive (reported / supported / altered / fact_check / old) -> answer in about 1 second
  -> otherwise the pipeline below, with close headlines added as extra evidence
```

Background: `services/feeds.py` downloads the feeds in `data/feeds.json` into `db/headlines.py`
(tables `headlines` + `headlines_fts`, `PRAGMA user_version=1`). `GET /health` reports the build version
and index status; the extension warns when its version differs from the backend's.

## v0.4.0 flow

User action grants activeTab access -> scripts are injected on demand -> local normalization
and triage -> FastAPI repeats validation -> concurrent SQLite archive and Tavily search ->
deduplicated sources -> Gemini stance evaluation or offline exact-claim archive rating ->
validated citations and on-page result. Screenshots are cropped and OCR-processed locally
in the offscreen document before review. They never reach the backend.

SQLite stores validated JSON records, FTS5 text, and model-tagged vectors. Embedding adapters
support Gemini or optional local sentence-transformers inference. Missing configuration
degrades explicitly to keyword/exact archive search. See [IMPLEMENTATION.md](IMPLEMENTATION.md)
for current details; the foundational component map below is retained for orientation.

## System Overview

UnFake is a two-part system:

1. **Browser Extension** (client) — Manifest V3 Chrome extension
2. **FastAPI Backend** (server) — Python REST API

They communicate over HTTP (`POST /api/v1/verify`).

## Component Map

```
┌─────────────────────────────────────────────────────────────┐
│  BROWSER EXTENSION (Manifest V3)                            │
│                                                             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │   Popup       │  │  Content     │  │  Background       │  │
│  │  (popup.html) │  │  Script      │  │  Service Worker   │  │
│  │              │  │  (content.js)│  │  (service-worker) │  │
│  │  - Status    │  │  - Text sel  │  │  - Context menu   │  │
│  │  - Manual    │  │  - Modal UI  │  │  - API calls      │  │
│  │    input     │  │  - Results   │  │  - Message hub    │  │
│  └──────┬───────┘  └──────┬───────┘  └─────────┬────────┘  │
│         │                  │                     │           │
│         └──── chrome.runtime.sendMessage ────────┘           │
└───────────────────────────────┬─────────────────────────────┘
                                │ HTTP POST
                                ▼
┌─────────────────────────────────────────────────────────────┐
│  FASTAPI BACKEND                                            │
│                                                             │
│  ┌────────────┐   ┌──────────────────────────────────────┐  │
│  │  API Router │──▶│  Services                            │  │
│  │  /api/v1/   │   │                                      │  │
│  │  verify     │   │  ┌──────────────┐ ┌──────────────┐  │  │
│  │             │   │  │ Preprocessor │ │ Triage Engine│  │  │
│  └────────────┘   │  └──────┬───────┘ └──────┬───────┘  │  │
│                    │         │                 │          │  │
│                    │         ▼                 ▼          │  │
│                    │  ┌──────────────┐ ┌──────────────┐  │  │
│                    │  │  Retrieval   │ │  Evaluator   │  │  │
│                    │  │  Service     │ │  (RAG)       │  │  │
│                    │  └──────┬───────┘ └──────────────┘  │  │
│                    └─────────┼────────────────────────────┘  │
│                              │                               │
│                    ┌─────────┼────────────┐                  │
│                    │         ▼            │                  │
│                    │  ┌──────────┐  ┌────────────┐          │
│                    │  │  SQLite  │  │ Web Search │          │
│                    │  │ + Vector │  │  Provider  │          │
│                    │  └──────────┘  └────────────┘          │
│                    │     Data Layer                │          │
│                    └──────────────────────────────┘          │
└─────────────────────────────────────────────────────────────┘
```

## Data Flow

1. User selects text → content script captures it
2. Content script → service worker via `chrome.runtime.sendMessage`
3. Service worker → `POST /api/v1/verify` via `fetch`
4. Backend preprocesses → triages → retrieves → evaluates
5. Backend returns JSON response
6. Service worker → content script with result
7. Content script renders the modal on the page

## Key Design Decisions

| Decision | Rationale |
|---|---|
| **Manifest V3** | Required for new Chrome extensions. Uses service workers instead of persistent background pages. |
| **FastAPI** | Lightweight, async-ready, automatic OpenAPI docs, Pydantic validation. |
| **SQLite** | Simple, serverless, file-based. Suitable for an academic project's local fact-check archive. |
| **All CSS prefixed `unfake-`** | Prevents style collisions when injecting into arbitrary webpages. |
| **Stub-first approach** | Proves end-to-end communication before building real verification logic. |

## File Structure

See [README.md](../README.md) for the full directory listing.
