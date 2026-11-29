# Agentic RAG IT Support Copilot

An evidence-aware IT support assistant deployed on DigitalOcean. The FastAPI backend runs a LangGraph workflow that checks the company knowledge base first, evaluates the retrieved evidence, and uses Tavily web search only when internal evidence is insufficient. A browser UI displays the response, its source citations, and the agent's decision trace.

This project is designed for a hosted deployment and can also be run locally for development. It is intentionally lightweight, easy to configure, and suitable for experimenting with grounded answers, retrieval quality, and evidence-based fallback behavior.

The repository also contains [Agentic_RAG.ipynb](./Agentic_RAG.ipynb), the instructor-style notebook demo from which the workflow was developed.

## Quick start

The application is deployed on DigitalOcean, but the repository can also be run locally for development and testing.

1. Create and activate a Python environment.
2. Install dependencies with `python -m pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` (or use `.conda_env/.env`) and populate the required keys.
4. Index the sample knowledge base with `python ingest_sample_kb.py`.
5. Start the app with `python run.py`.
6. Open `http://127.0.0.1:8080` in the browser for local development.

The app exposes the chat UI, health endpoint, and FastAPI docs at `/docs`.

## Features

- Chat interface with example IT support questions.
- LangGraph routing for direct messages and IT questions.
- Pinecone retrieval with local Hugging Face embeddings.
- Evidence grading, Tavily web fallback, and a bounded query-rewrite retry.
- Answers with source labels, citations, and a workflow trace.
- Persistent conversations with browser refresh and backend restart recovery.
- Authenticated PDF, TXT, Markdown, and DOCX ingestion with page-aware OCR and opt-in visual descriptions.
- SQLite audit records for questions, selected source, and workflow trace.
- Health endpoint and FastAPI interactive API documentation.

## Workflow

```text
Question
   |
   v
Route: direct conversation or IT support
   |-- direct --------------------------> Direct answer
   |
   v
Retrieve from Pinecone company KB
   |
   v
Grade private evidence
   |-- good ----------------------------> Grounded private-KB answer
   |
   v
Search Tavily and grade web evidence
   |-- good ----------------------------> Grounded web answer with citations
   |-- weak --> Rewrite query and retry (bounded)
                    |
                    v
             Insufficient-evidence response
```

## Technology

| Component | Technology |
| --- | --- |
| Web application and API | FastAPI, Uvicorn, Jinja2 |
| User interface | HTML, CSS, JavaScript |
| Agent orchestration | LangGraph |
| Chat model | OpenRouter through `ChatOpenAI` |
| Embeddings | Hugging Face `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) |
| Vector database | Pinecone |
| Web search fallback | Tavily |
| Conversation ownership and LangGraph checkpoints | SQLite |
| Audit storage | Separate SQLite database |

Hugging Face embeddings run locally after the model is downloaded; this avoids a paid embedding API. OpenRouter, Tavily, and Pinecone are separate services and may have usage limits or charges depending on your account and plan.

## Design decisions

- **Prefer internal evidence.** The graph searches the private knowledge base first and grades the retrieved evidence. It uses Tavily only when private evidence is insufficient, then retries with one rewritten query before abstaining. This keeps answers tied to company material when available and bounds fallback cost and latency.
- **Keep embedding generation local.** The Hugging Face embedding model avoids sending document text to a separate embedding API. The chat and optional visual analysis use OpenRouter, web fallback uses Tavily, and vectors are stored in Pinecone; review those data flows for your organization's requirements.
- **Treat OCR and visual analysis as separate jobs.** PDF text and tables are extracted directly first. OCR.space handles rendered pages with little selectable text and embedded image text; the vision model is reserved for selected diagrams, screenshots, charts, and other visual information. This avoids sending every page as an image and allows selectable text/OCR to remain indexed when vision is unavailable.
- **Use OCR.space for scanned text.** The OCR.space free API receives selected page images over HTTPS and extracts visible text. The application sends one page or embedded image per request and bounds the file size to the configured free-tier limit. OCR is subject to the provider's quotas and availability; it does not interpret diagrams. The optional Gemma/OpenRouter vision path handles visual structure separately.
- **Activate document replacements only after verification.** Each upload is parsed and chunked as a new generation, upserted to Pinecone, and fetched back before the registry switches the active generation. If parsing or verification fails, the previous active generation remains available. Cleanup is scoped to that document.
- **Keep audit data useful while limiting content retention.** New chat audit rows retain outcome, source references, timings, and question length, not the question text. Ingestion audit rows retain status and safe diagnostics, not document contents or model responses.
- **Use SQLite for a simple single-host deployment.** SQLite keeps local development and single-host state operationally simple. It does not provide shared state or cross-host locking; use managed shared storage before scaling to multiple instances. See the [DigitalOcean App Platform production notes](#digitalocean-app-platform-production-notes).

## Project structure

```text
.
├── app/
│   ├── api/routes.py          # Health, chat, and authenticated ingestion endpoints
│   ├── core/                  # Settings and logging
│   ├── rag/                   # LangGraph workflow, state, and Pinecone integration
│   ├── services/              # Document loading/chunking and SQLite audit
│   └── main.py                # FastAPI application and UI route
├── data/
│   └── sample_kb/             # Sample IT handbook and service-desk runbook
├── static/                    # Browser CSS and JavaScript
├── templates/index.html       # Chat and document-ingestion interface
├── uploads/                   # Local uploaded documents (not committed)
├── Agentic_RAG.ipynb          # Notebook demonstration
├── ingest_sample_kb.py        # Index the sample knowledge base
├── run.py                     # Start the local web application
└── requirements.txt
```

## Requirements and setup

- Python 3.12 recommended.
- Conda, or another Python environment manager.
- API keys for OpenRouter and Pinecone; a Tavily key is needed when the graph uses web fallback.

From the repository root, create and activate an environment and install dependencies:

```powershell
conda create -n agentic-rag python=3.12 -y
conda activate agentic-rag
python -m pip install -r requirements.txt
```

Configure credentials in a `.env` file at the repository root or in `.conda_env/.env`. The application reads either location. Start from `.env.example` if useful:

```dotenv
OPENROUTER_API_KEY=your_openrouter_api_key
PINECONE_API_KEY=your_pinecone_api_key
TAVILY_API_KEY=your_tavily_api_key
ADMIN_EMAIL=your-google-email@example.com
```

Set `ADMIN_EMAIL` to the verified Google account email that should receive the `admin` role. All other Google accounts receive the `user` role. Leave it empty to disable admin access. Keep `.env` private; never commit credentials or upload real company documents to Git.

## Index sample knowledge

The sample handbook and service-desk runbook are included under `data/sample_kb/`. Index them into Pinecone with:

```powershell
python ingest_sample_kb.py
```

The configured defaults are Pinecone index `fde-it-support-rag` and namespace `company-it-kb`. Settings may be overridden using environment variables, including `PINECONE_INDEX_NAME`, `PINECONE_NAMESPACE`, `EMBEDDING_MODEL`, `TOP_K`, and `MAX_RETRIES`. The index dimension must match the embedding model; the application reports a mismatch rather than deleting an existing index. The first local embedding run may download the Hugging Face model.

### Reset and rebuild the demo knowledge base

For an intentional clean rebuild, run this local-only script from the project root:

```powershell
python reset_demo_knowledge_base.py
```

The script is not an API route. It refuses configurations other than this demo's `fde-it-support-rag` index and `company-it-kb` namespace, prints both targets, and requires you to type `fde-it-support-rag/company-it-kb`. It deletes vectors only from that namespace, verifies Pinecone reports zero vectors, and then clears only `documents`, `document_generations`, and `document_locks` in `DOCUMENT_REGISTRY_DB_PATH`. It does not delete the Pinecone index, uploaded files, users, sessions, conversations, messages, or audit history. If Pinecone does not report an empty namespace, it leaves the registry unchanged.

After the reset, re-index the sample handbook and runbook with `python ingest_sample_kb.py`. To re-index original uploads, sign in with an admin account and upload each preserved source document again using **Index document**. The current uploaded PDF remains in `uploads/`; the reset script does not remove it.

The sample loader has an explicit per-file access map in `ingest_sample_kb.py`. Both bundled sample files are set to `pending_review` because their audience has not been confirmed; an admin can classify them in the **Document access review** list before they become searchable. New uploads with no selected level also default to `pending_review`. Select **All authenticated users** or **Administrators only** only when that audience is intended.

## Run the application locally

```powershell
python run.py
```

The local runner starts on `http://127.0.0.1:8000`, matching the Google OAuth callback configured for local development. The API health endpoint is `http://127.0.0.1:8000/api/health`, and interactive API documentation is available at `http://127.0.0.1:8000/docs`.

### Google sign-in (local development)

The browser UI supports Google OIDC sign-in. Add `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `GOOGLE_REDIRECT_URI`, and `SESSION_SECRET` to the active environment file. `SESSION_SECRET` should be a random value with at least 32 characters; generate one locally with `python -c "import secrets; print(secrets.token_urlsafe(48))"`. Do not commit the resulting value.

For the configured callback `http://localhost:8000/auth/google/callback`, add that exact URL to the OAuth client's authorized redirect URIs, then start the app:

```powershell
python run.py
```

Open `http://localhost:8000`, choose **Continue with Google**, and complete the Google sign-in. The UI should then show the signed-in user's name and a **Logout** button. `GET /api/auth/me` reports the current app session. The app stores users and hashed session identifiers in the existing conversation SQLite database. The browser's short-lived signed OAuth transaction cookie contains only OIDC state/nonce/PKCE data; Google tokens are not retained. Local HTTP is allowed only for localhost; use HTTPS for deployed callbacks and set `APP_ENV=production` so cookies are marked Secure.

Set `ADMIN_EMAIL` in the active environment file to the verified Google email for the initial administrator. On startup and Google sign-in, that matching account is assigned `admin`; all other accounts are assigned `user`. The role is stored on the server-side application user and is not accepted from browser input. Leave `ADMIN_EMAIL` empty to make every account a normal user.

Conversations are stored in `CONVERSATION_DB_PATH` (default `data/conversations.db`). The LangGraph checkpointer and the conversation ownership registry share this database connection, while audit records remain in `AUDIT_DB_PATH`. SQLite is suitable for local development and a single host with durable disk storage. Before scaling to multiple app replicas, move the checkpointer, ownership registry, audit records, and document registry to shared managed database storage. This app currently configures SQLite for these stores.

To run the local app on port 8080 instead, launch `uvicorn app.main:app --host 127.0.0.1 --port 8080 --reload` directly. Use the callback URL and browser origin configured for that run.

## Deployment

The Dockerfile is configured for a containerized web service. It listens on the `PORT` environment variable (default `8080`) and binds to `0.0.0.0` inside the container. The local development runner in `run.py` binds to `127.0.0.1:8080`; use the Dockerfile command for a hosted service.

### DigitalOcean App Platform production notes

The container's local filesystem is temporary on App Platform. Files written there can be lost when an instance is replaced, and each instance has its own filesystem. App Platform does not support persistent volumes. This app currently writes conversations, audit records, the document registry, and uploaded source files to local SQLite databases and the local `uploads/` directory. Do not treat those local paths as durable production storage on App Platform. Before accepting persistent conversations or document uploads, migrate these stores to durable services (for example, a managed database for SQLite-backed state and Spaces for uploaded files) and configure backups. The app's current SQLite document registry and local upload workflow are not multi-instance safe.

Configure production values as App Platform runtime environment variables; do not commit a `.env` file or bake secrets into the image. At minimum, set `APP_ENV=production`, `OPENROUTER_API_KEY`, `PINECONE_API_KEY`, `OCR_SPACE_API_KEY`, `TAVILY_API_KEY` when using web fallback, and `ADMIN_EMAIL` to the verified Google account that should receive admin access. `APP_ENV=production` marks session cookies Secure. Set `PINECONE_INDEX_NAME`, `PINECONE_NAMESPACE`, and the embedding model/dimension to the intended production corpus. The app can create the configured Pinecone index if it is missing, so verify the target credentials and index settings before startup.

App Platform can check `GET /api/health` on port `8080` (or the configured HTTP port). This endpoint currently confirms only that the web process responds; it does not verify database or provider connectivity. The Docker image downloads the Hugging Face embedding model on first use, which can add startup time and runtime disk/memory usage. Review deployment logs and memory/disk metrics before increasing traffic or enabling multiple instances.

## Run with Docker

Build the image from the repository root, where the root-level `Dockerfile` and `.dockerignore` are located:

```powershell
docker build -t agentic-rag .
docker run --rm -p 8080:8080 --env-file .conda_env/.env agentic-rag
```

Alternatively, pass the path to your root `.env` file. Provide the required OpenRouter, Pinecone, and Tavily credentials, and set `ADMIN_EMAIL` to enable admin-only uploads and audit access. The container listens on port `8080` and is exposed locally at `http://127.0.0.1:8080`. Container-local audit records and uploads are not persistent when the container is removed unless you configure Docker volumes.

The Docker build installs CPU-only PyTorch for the local Hugging Face embedding model to avoid CUDA packages. If the platform builder still runs out of memory, increase the build instance memory; the embedding model also uses memory at runtime.

To ask a question from the API:

```powershell
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8080/api/chat `
  -ContentType "application/json" `
  -Body '{"question":"How do I connect to the company VPN?"}'
```

The response includes `answer`, `source_used`, `trace`, `citations`, `rewritten_query`, and `conversation_id`. Pass that ID in subsequent `/api/chat` requests to continue the thread. `POST /api/conversations` starts a new thread; `GET /api/conversations/{conversation_id}` resumes its visible message history. Both endpoints require the Google-backed application session and bind each conversation to the authenticated user's application ID.

## Add a company document

Sign in with the Google account configured by `ADMIN_EMAIL`, then use **Add company document** to choose a PDF, TXT, Markdown, or DOCX file. The `/api/ingest` endpoint requires an authenticated application session with the server-stored `admin` role.

PDF ingestion first extracts selectable page text and detected tables. Pages with little selectable text are rendered and sent to the configured OCR provider. Relevant pages with large embedded images or many vector drawings are rendered as complete pages for visual analysis, subject to `PDF_VISION_MAX_PAGES`. The example configuration uses `VISION_MODEL=nvidia/nemotron-3.5-super-vl:free` for visual analysis. The vision client reuses `OPENROUTER_API_KEY` and `OPENROUTER_BASE_URL` unless `VISION_API_KEY` or `VISION_BASE_URL` overrides them. Keep the base URL as an API root (for OpenRouter, `https://openrouter.ai/api/v1`); the OpenAI-compatible client adds `/chat/completions` once, and a configured URL that already ends in that path is normalized first. The main chat model remains controlled separately by `OPENROUTER_MODEL`. When there are visual pages but vision is unavailable, the upload response reports `vision_status` as `not_configured` or `partial`; successfully described pages report `completed`. Text and OCR continue to be indexed where possible. Provider errors, empty responses, and page-limit skips appear as warnings.

OCR defaults to OCR.space (`OCR_PROVIDER=ocr_space`). It processes rendered pages with little selectable text and embedded images on text-bearing pages; it does not run on every page. Configure `OCR_SPACE_API_KEY`, `OCR_SPACE_API_URL` (default `https://api.ocr.space/parse/image`), and `OCR_SPACE_ENGINE` (default `2`). OCR.space receives page images using its HTTPS multipart API; each PDF page is submitted individually and images are resized/re-encoded to fit the free-tier 1 MB file limit. Inputs that cannot be reduced below `OCR_SPACE_MAX_FILE_BYTES` fail that page with a warning. OCR.space free-tier limits include 25,000 requests/month, 500 requests/day per IP, a 1 MB file size limit, and a 3-page PDF limit; page-by-page processing keeps each request within that PDF page cap, but ingestion can still hit the API quota. OCR.space extracts text and does not interpret diagrams; visual descriptions remain a separate, selective Gemma/OpenRouter step. Set `OCR_PROVIDER=none` to disable OCR. `OCR_TIMEOUT_SECONDS`, render DPI, page text threshold, visual thresholds, maximum rendered pixel count (`PDF_VISION_MAX_PIXELS`), maximum image payload bytes (`PDF_VISION_MAX_IMAGE_BYTES`), and maximum number of vision pages are configurable. Oversized pages/images and provider failures are reported as upload warnings while other extracted content continues through indexing.

To try PDF ingestion locally, set `ADMIN_EMAIL` to your verified Google account email, plus `OCR_SPACE_API_KEY` and `OPENROUTER_API_KEY`, in the active env file (`.conda_env/.env` takes precedence over the root `.env`). Restart the app, sign in with that Google account, and upload a small PDF from **Add company document**. Check the returned page, OCR, and vision status fields and then ask a question grounded in its visual content to verify retrieval. Run the mocked, no-paid-API unit suite with `python -m unittest discover -s tests -v` (or `.\.conda_env\python.exe -m unittest discover -s tests -v`). OpenRouter free-model limits vary by account and may change; check the current key's allowance through OpenRouter's key API or dashboard. A free route may be rate-limited or temporarily unavailable; such pages are marked partial and their ordinary text/OCR remain indexed. Select another model that explicitly lists image input in the [OpenRouter model browser](https://openrouter.ai/models?input_modalities=image) by changing `VISION_MODEL`; do not change `OPENROUTER_MODEL` unless you intend to change chat behavior.

Ingestion audit records store document identifiers, version, status, vision status, and safe warning diagnostics. They do not store document text, image payloads, API keys, or model responses.

## Audit history

`audit.db` remains separate from conversation ownership/history and the LangGraph checkpoint database. Chat records include a generated request ID, conversation ID, outcome (`answered`, `insufficient_evidence`, or `failed`), route, source/page/chunk references, evidence grades, web fallback flag, rewrite/retry counts, total latency, and workflow node timings. New audit rows do not retain the question text; they retain only its character count. Query rewriting traces are stored as stage labels, without rewritten text. Ingestion records include status, request ID, duration, vision status, error category, and safe diagnostics.

On startup, `init_db()` applies an additive SQLite migration to the existing audit tables and creates indexes for timestamp, request, conversation, outcome, route, document, and ingestion status filters. Existing rows remain in place. Audit and ingestion endpoints require a valid application session whose server-stored user role is `admin`.

The copilot page shows the **Audit Dashboard** and document-ingestion controls only to admin users. The browser sends its existing HttpOnly-backed session automatically; no shared admin key is sent by the frontend. The dashboard shows request totals, failure rate, private-KB answers, web fallback, insufficient-evidence outcomes, average latency, recent request/ingestion errors, source/page references, and per-request workflow timelines. Date, outcome, and workflow route filters are applied to the request metrics and history; ingestion history follows the date range. Loading, empty, and error states are shown explicitly.

```powershell
Use the dashboard while signed in with the configured admin Google account. For direct API inspection, call these endpoints from the authenticated browser session or provide its session cookie using a trusted local client.
```

History supports pagination and filters for conversation/request/outcome or ingestion document/status, plus ISO timestamp bounds `from_ts` and `to_ts`. Metrics separate successfully answered requests from insufficient-evidence and failed requests. Keep the audit database access-controlled and apply an appropriate retention policy; legacy rows retain the question text they already stored, but audit inspection endpoints do not return that legacy text.

The document registry is stored in `DOCUMENT_REGISTRY_DB_PATH` (default `data/document_registry.db`), separately from conversations and audit records. It assigns durable document identities, tracks ingestion generations, and records which fully verified generation is active. Uploads are parsed and chunked, upserted, fetched back by expected chunk IDs, and only then activated in a SQLite transaction. Retrieval filters to active generations and continues to include older vectors that have no generation metadata until a replacement for their document is activated. Failed or incomplete generations remain inactive. Cleanup after activation is restricted to the selected `document_id`; stale chunk IDs from a retried generation are recorded for cleanup recovery.

The first upload for a filename adopts the previous filename hash as a migration bridge, then records it in the registry. Existing vectors are not reset or globally migrated. Reupload that filename to replace the registered document. To create a second logical document with the same filename, send the multipart form field `new_document=true`; subsequent updates must include that returned `document_id`. If a filename already has multiple registered documents, upload returns HTTP 409 with their IDs instead of guessing. The UI's normal upload remains unchanged for unambiguous filenames. `DELETE /api/ingest/{document_id}` requires an authenticated admin session and removes that document's vectors, records a registry tombstone so delayed legacy vectors stay hidden, and removes its versioned local uploads.

The registry and upload files must be on persistent storage and backed up together. SQLite locking is intended for a single-host app. Before running multiple app replicas, migrate the registry to a shared transactional database with cross-process advisory locking; the active pointer and Pinecone writes cannot participate in one distributed transaction. A process crash after activation but before cleanup is safe for retrieval: the registry continues to select the new generation and the next successful replacement retries document-scoped cleanup. Legacy vectors without `document_id` remain available for compatibility and require an explicit inventory/migration before they can be safely associated with a document.

Every new chunk stores `document_id`, content-hash `document_version`, `generation_id`, `chunk_id`, source filename, page, content type, ingestion timestamp, provenance, and existing multimodal metadata. Chunk IDs are deterministic within a generation and include the generation ID, so changes in OCR or vision output produce distinct chunks. Private KB citations include page numbers so generated descriptions can be checked against the original PDF.

## RAG evaluation

The versioned, compact dataset is `evals/dataset.json`. It covers private-KB facts, contextual follow-ups, PDF diagrams/charts/screenshots, web fallback, misleading retrieval candidates, missing or conflicting evidence, and abstention. Each case records expected facts, source/page evidence, and whether the graph should abstain. Add a case there and run the offline evaluator before relying on it; dataset validation checks required fields, unique IDs, evidence page types, and fixture shape.

Run the deterministic no-provider evaluation (default) and the ordinary unit suite with:

```powershell
.\.conda_env\python.exe evaluate_rag.py
.\.conda_env\python.exe -m unittest discover -s tests -v
```

The runner invokes the existing `workflow.build_graph()` and injects fixture retrieval, model, and web-search responses in offline mode. It does not initialize Pinecone or call OpenRouter/Tavily. Results are written to `evals/reports/rag_eval_<UTC timestamp>.json` (ignored by git so local run artifacts do not accumulate in commits); stdout lists metric values and failed case IDs. The report records dataset version, safe configuration and model identifiers. It excludes raw prompts, answers, retrieved text, and credentials.

Metrics are averaged only across cases with a defined denominator. Recall@5 is the fraction of expected source/page pairs present in the first five retrieved candidates; MRR is the reciprocal rank of the first expected pair. Citation precision is the share of emitted citations matching expected evidence; citation coverage is the share of expected source/pages cited. Answer correctness is the fraction of expected fact strings found in the normalized answer (a simple exact fact check, not semantic judging). Abstention precision/recall/accuracy compare insufficient-evidence outcomes against cases marked `should_abstain`. `null` means a metric was not measurable for that case set. Offline answer/citation scores use deterministic fixtures and are evaluator plumbing baselines; they do not measure provider quality.

An optional real-provider evaluation requires deliberate opt-in and reads the index currently configured by the environment:

```powershell
.\.conda_env\python.exe evaluate_rag.py --mode live --confirm-live
```

This can consume embedding, OpenRouter, and Tavily usage. It verifies that the configured Pinecone index already exists and uses the existing retrieval/workflow path; it never creates an index, ingests documents, upserts, or deletes vectors. Ensure the configured namespace and document registry point to the intended non-production evaluation corpus before running it. Live results are not deterministic and should be interpreted as a snapshot of those providers and that corpus. No live evaluation is run by the regular test suite.

## Hosted data and security

- `data/audit.db` stores chat questions, selected answer source, and workflow traces. Treat it as sensitive runtime data whether the app is running locally or in the cloud.
- `data/conversations.db` stores LangGraph execution checkpoints and a separate conversation ownership table. The graph uses LangGraph's message state for turns and restricts checkpoint deserialization to its safe built-in type allowlist. Do not put credentials or unnecessary sensitive data in chat messages.
- Uploaded documents under `uploads/` are runtime data. Review and remove them according to your organization's retention requirements.
- Questions and retrieved context may be sent to OpenRouter; fallback searches are sent to Tavily; embeddings are computed locally and vectors are stored in Pinecone. Do not use confidential data unless these services are approved for it.
- The sample handbook and runbook are demo content, not real company policy. Replace them with documents you are authorized to use.
- This project is suitable for a managed deployment such as DigitalOcean, but it still requires review of identity/access controls, upload limits and validation, secrets management, logging, privacy, and operational monitoring before production use at scale.
# DigitalOcean App Platform deployment (Dockerfile)

Deploy the GitHub `main` branch as a Dockerfile app using the repository-root
`Dockerfile`. Leave the build and run command overrides blank so App Platform
uses the Dockerfile. The container serves HTTP on port `8080` and binds to
`0.0.0.0`; configure the app's HTTP port as `8080`. The health endpoint is
`/api/health`.

The image does not install Tesseract. OCR uses OCR.space over HTTPS, so set
`OCR_PROVIDER=ocr_space`, `OCR_SPACE_API_KEY`, `OCR_SPACE_API_URL`, and
`OCR_SPACE_ENGINE`. The default API URL is `https://api.ocr.space/parse/image`
and the default engine is `2`. Keep the API key in an encrypted App Platform
environment variable. Scanned pages and embedded images are sent individually;
large images are re-encoded within the free-tier 1 MB file limit. OCR remains
selective according to the existing PDF page and image heuristics.

Configure these runtime variables in App Platform (use encrypted/secret values
for credentials):

- Required credentials: `OPENROUTER_API_KEY`, `PINECONE_API_KEY`,
  `OCR_SPACE_API_KEY`,
  `ADMIN_EMAIL` for admin access.
- `TAVILY_API_KEY` is required when web search/fallback is enabled; set it for
  the current application configuration.
- Set `APP_ENV=production` and retain the existing `PINECONE_INDEX_NAME` and
  `PINECONE_NAMESPACE` values used by your indexed data.
- Preserve the existing model/provider configuration: `OPENROUTER_BASE_URL`,
  `OPENROUTER_MODEL`, `VISION_PROVIDER`, `VISION_MODEL`, and any explicit
  `VISION_API_KEY`/`VISION_BASE_URL` overrides. `VISION_API_KEY` may use the
  OpenRouter key when no override is supplied. Set `OPENROUTER_MODEL` to
  `nvidia/nemotron-3.5-lightning:free` for chat and `VISION_MODEL` to
  `nvidia/nemotron-3.5-super-vl:free` for visual PDF descriptions.
- OCR variables are `OCR_PROVIDER`, `OCR_SPACE_API_KEY`, `OCR_SPACE_API_URL`,
  `OCR_SPACE_ENGINE`, `OCR_SPACE_MAX_FILE_BYTES`, and `OCR_TIMEOUT_SECONDS`.
  Optional ingestion tuning variables include `PDF_VISION_MAX_PAGES`,
  `PDF_VISION_MIN_IMAGE_AREA_RATIO`, `PDF_VISION_MIN_DRAWINGS`,
  `PDF_RENDER_DPI`, `PDF_VISION_MAX_PIXELS`, `PDF_VISION_MAX_IMAGE_BYTES`,
  and `PDF_MIN_TEXT_WORDS`. Omit these to use application defaults.

Do not commit `.env` files. `.env.example` contains placeholders only; copy the
needed variable names into App Platform and enter actual secrets there.

**Persistent data:** App Platform's container filesystem is ephemeral. This
application keeps audit, conversation/checkpoint, and document registry SQLite
databases under `data/`, and uploaded source files under `uploads/`. These files
must be moved to durable storage before relying on them across redeployments or
multiple instances. Pinecone vectors are remote; the local sample knowledge
directory is repository content. DigitalOcean documents the storage options at
[App Platform persistent data](https://docs.digitalocean.com/products/app-platform/how-to/store-data/).
This deployment setup does not migrate the local databases or uploads.

Local Docker smoke run:

```powershell
docker build -t agentic-rag .
docker run --rm -p 8080:8080 --env-file .conda_env/.env agentic-rag
```
