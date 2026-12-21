# Agentic RAG IT Support Copilot

An authenticated IT-support copilot implemented as a FastAPI application. The browser UI sends questions to a server-side LangGraph workflow. The workflow resolves conversation context, routes greetings separately from knowledge questions, searches the private Pinecone knowledge base first, grades the retrieved evidence, and falls back to Tavily web search with a bounded rewrite retry when private evidence is insufficient.

Administrators can upload PDF, TXT, Markdown, and DOCX documents. PDF ingestion extracts page text and tables, optionally calls OCR.space for rendered pages, optionally calls an OpenAI-compatible vision model for selected visual pages, chunks the resulting documents, creates local Hugging Face embeddings, upserts vectors to Pinecone, verifies them by ID and metadata, and activates a new document generation only after verification. Conversation/checkpoint data, audit records, and document lifecycle data are stored in separate SQLite databases.

The repository contains the application code, browser assets, sample knowledge-base files, unit tests, and a deterministic/offline RAG evaluation harness. It does not contain a separate frontend build system or a queue worker.

## Table of contents

- [Project objectives](#project-objectives)
- [High-level architecture](#high-level-architecture)
- [Database Architecture & SQL Schema Documentation](#database-architecture--sql-schema-documentation)
  - [Database inventory](#database-inventory)
  - [Overall database architecture](#overall-database-architecture)
  - [conversations.db](#conversationsdb)
  - [audit.db](#auditdb)
  - [document_registry.db](#document_registrydb)
  - [How the Database Layer Works](#how-the-database-layer-works)
  - [Database security](#database-security)
  - [Initialization, inspection, backup, and restore](#initialization-inspection-backup-and-restore)
- [API reference](#api-reference)
- [Setup and installation](#setup-and-installation)
- [Security architecture](#security-architecture)
- [Known Limitations and Security Gaps](#known-limitations-and-security-gaps)

## Project objectives

- Prefer answers grounded in the private company knowledge base.
- Keep retrieval access-controlled by the authenticated application role and document classification.
- Preserve conversation continuity through LangGraph checkpoints.
- Fall back to public web evidence only when private evidence is weak.
- Abstain when bounded retrieval and web-search attempts do not produce sufficient evidence.
- Make document replacement safe by staging, verifying, and activating generations atomically in the registry.
- Retain operational audit metadata without storing new question text or document contents.

## Key features

- Google OpenID Connect login with Authlib.
- Opaque, hashed, server-side application sessions in SQLite.
- `user` and `admin` roles derived from the configured `ADMIN_EMAIL`.
- Browser chat UI with conversation resume, citations, source label, and workflow trace.
- LangGraph routing for direct conversational answers and IT-support questions.
- Local normalized Hugging Face embeddings with a 384-dimensional default model.
- Pinecone retrieval filtered to active document generations and allowed access levels.
- Evidence grading with exact supporting chunk IDs.
- Tavily web fallback and one bounded query-rewrite retry by default.
- PDF text/table extraction, OCR.space integration, and selective vision-model analysis.
- Document registry with document IDs, content versions, generations, active pointers, access levels, and deletion tombstones.
- Pinecone fetch-and-metadata verification before generation activation.
- Admin-only audit dashboard and document access review controls.
- Unit tests and an offline/live evaluation harness.

## Technology stack

| Area | Implementation |
| --- | --- |
| HTTP application | FastAPI, Uvicorn, Starlette `SessionMiddleware` |
| HTML/UI | Jinja2 template, browser JavaScript, CSS; no frontend bundler |
| Authentication | Google OIDC through Authlib; application sessions in SQLite |
| Workflow | LangGraph `StateGraph` with `MessagesState`-based `AgentState` |
| Chat and grading model | `ChatOpenAI` pointed at the configured OpenAI-compatible/OpenRouter endpoint |
| Embeddings | `HuggingFaceEmbeddings`, default `sentence-transformers/all-MiniLM-L6-v2` |
| Vector store | Pinecone through `PineconeVectorStore` |
| Web search | `TavilySearch` |
| PDF/text processing | PyMuPDF, `PyPDFLoader`, `TextLoader`, `python-docx`, `RecursiveCharacterTextSplitter` |
| OCR | OCR.space HTTP API, when `OCR_PROVIDER=ocr_space` |
| Packaging/deployment | `requirements.txt`, root `Dockerfile`, `run.py` |

## High-level architecture

```mermaid
flowchart LR
    U[User]
    B[Browser frontend\ntemplates/index.html\nstatic/js/app.js]
    F[FastAPI app\napp/main.py]
    A[Authentication\nGoogle OIDC + app sessions]
    R[API routes\napp/api/auth.py\napp/api/routes.py]
    C[Conversation service\nconversations.db]
    G[LangGraph workflow\napp/rag/workflow.py]
    E[Hugging Face embeddings\nlocal model]
    P[(Pinecone\nindex and namespace)]
    L[LLM provider\nOpenAI-compatible/OpenRouter]
    T[Tavily web search]
    I[Document ingestion\napp/services/ingestion.py]
    O[OCR.space\noptional]
    V[Vision model\noptional OpenAI-compatible endpoint]
    D[(SQLite document registry\ndocument_registry.db)]
    Q[(SQLite audit DB\naudit.db)]
    Google[Google OIDC]

    U --> B
    B -->|HTTP/fetch + session cookie| F
    F --> A
    A -->|OIDC redirect/callback| Google
    F --> R
    R --> C
    R --> G
    G -->|chat, routing, grading, answer| L
    G -->|embedding + vector query| E
    E --> P
    G -->|fallback search| T
    R -->|admin upload| I
    I --> O
    I --> V
    I --> E
    I --> P
    I --> D
    R --> Q
    C -->|LangGraph checkpoints| C
```

The browser does not call Pinecone, the LLM provider, Tavily, OCR.space, the vision endpoint, or SQLite directly. Those interactions occur in the backend process or its service integrations.

## Architecture explanation

### Startup and initialization

Importing `app.main` creates the module-level `app` by calling `create_app()`. `create_app()` configures logging, reads cached settings from `app/core/config.py`, creates a FastAPI instance, conditionally installs the signed short-lived `google_oauth_transaction` cookie middleware when `SESSION_SECRET` is at least 32 characters, installs the request-ID middleware, includes the API and auth routers, mounts `/static`, and registers the `/` Jinja2 page route.

The FastAPI lifespan runs on startup. It calls `app.services.audit.init_db()`, opens the conversation SQLite connection, constructs and sets up `SqliteSaver` with `JsonPlusSerializer`, initializes `AuthenticationStore`, creates `DocumentRegistry`, and compiles the application graph through `app.rag.workflow.build_graph(checkpointer=checkpointer)`. These objects are placed on `app.state`. The conversation connection is closed during lifespan shutdown. Audit initialization failures are logged and do not prevent the rest of startup from being attempted.

`run.py` starts `uvicorn` with `app.main:app`, host `127.0.0.1`, port `8080`, and reload enabled. The container command uses `0.0.0.0` and the `PORT` environment variable, defaulting to `8080`.

### Frontend and browser-to-backend communication

`templates/index.html` is rendered at `/`. It references `/static/css/style.css` and `/static/js/app.js`. The JavaScript first calls `GET /api/auth/me`; unauthenticated users see the Google sign-in gate, while authenticated users see the chat shell. The browser stores only the conversation ID in `localStorage`; the application session is an HttpOnly cookie named `copilot_session`.

The browser creates or resumes a conversation through `/api/conversations` and `/api/conversations/{conversation_id}`, posts questions to `/api/chat`, renders `answer`, `source_used`, `citations`, and `trace`, and sends the conversation ID on subsequent questions. Admin controls call the document and audit endpoints. Citation URLs are validated both in `app/api/routes.py` and in the browser before they become links.

### FastAPI routes and services

`app/api/routes.py` owns the `/api` router. It validates Pydantic request bodies, applies authentication dependencies, checks conversation ownership, invokes the RAG workflow, writes query/ingestion audit records, and translates provider or replacement failures into HTTP responses. `app/api/auth.py` owns Google login, callback, logout, the current-user endpoint, and the reusable `require_authenticated_user` and `require_admin_user` dependencies.

The route layer delegates conversation persistence to `app/services/conversations.py`, document lifecycle operations to `app/services/document_registry.py` and `app/services/document_replacement.py`, parsing/chunking to `app/services/ingestion.py`, vector operations to `app/rag/vectorstore.py`, and audit persistence to `app/services/audit.py`.

### Authentication, authorization, and sessions

`app/api/auth.py` registers a Google OIDC client with `openid email profile` scope and PKCE method `S256`. `/auth/google/login` validates the OAuth configuration and redirect URI before starting the redirect. `/auth/google/callback` exchanges the authorization response, requires `userinfo`, requires `email_verified is True`, requires `sub` and `email`, calls `AuthenticationStore.create_or_update_user()`, creates an opaque session with `AuthenticationStore.create_session()`, and sets the raw session token in the HttpOnly `copilot_session` cookie.

The signed `google_oauth_transaction` cookie contains only the short-lived Authlib state/nonce/PKCE transaction. Google access tokens are not stored by this application. `AuthenticationStore` hashes the opaque session token with SHA-256 and stores only the hash in `app_sessions`. Session lookup hashes the cookie value, joins it to `app_users`, and checks expiry. Logout deletes the server-side session and clears the cookie.

`AuthenticationStore.initialize()` creates or migrates `app_users` and `app_sessions` and makes the normalized configured `ADMIN_EMAIL` authoritative: the matching email receives `admin`, while other accounts receive `user`. `require_admin_user()` checks the stored role, not browser input. Conversation, ingestion, document-management, and audit routes use these dependencies as shown in the API table below.

### Conversations and LangGraph state

`POST /api/conversations` calls `create_conversation()` and stores a UUID `thread_id` with the authenticated `user_id`. The same SQLite connection is passed to LangGraph `SqliteSaver`, which persists graph checkpoints for that thread. `GET /api/conversations/{conversation_id}` first looks up the owner with `conversation_user_id()`, rejects missing or foreign conversations, and then calls `read_messages()` against the graph checkpoint to return human and AI message content.

`ask()` initializes `AgentState` with the current question, a `HumanMessage`, `authorization_role`, retry counters, trace, citations, retrieval result fields, and timing fields. When a thread ID is supplied, the compiled graph invokes with `configurable.thread_id`, allowing prior checkpointed messages to participate in context and persistence.

The graph nodes are `resolve_query`, `route_question`, `retrieve_kb`, `grade_kb`, `search_web`, `grade_web`, `rewrite_query`, `generate_from_kb`, `generate_from_web`, `direct_answer`, and `insufficient`. Each node is wrapped by `_timed_node()` to accumulate stage timings.

`resolve_query()` uses prior user turns to rewrite a follow-up into a standalone retrieval query when needed. `route_question()` sends normalized simple greetings, including punctuation variants such as `Hi, how are you?`, directly to `direct_answer`. It also deterministically sends explicit company/internal-support questions such as company-name, internal-policy, password-reset, VPN, and service-desk questions to the `kb` branch before asking the routing model. Remaining messages are classified by structured LLM output as `kb` or `direct`, with the router prompt preferring `kb` for factual/support questions and choosing `kb` when uncertain. The routing safeguard does not bypass document access filters; `retrieve_kb()` still obtains a role-filtered retriever, invokes it, and applies `rerank_exact_identifiers()` to promote exact technical identifiers. `grade_kb()` requires a structured `good` grade plus exact retrieved chunk IDs before accepting evidence. A good private grade reaches `generate_from_kb()`; a weak grade reaches `search_web()`.

`search_web()` calls Tavily with the current query and records web titles, URLs, content, and citations. `grade_web()` evaluates the returned public evidence. A good grade reaches `generate_from_web()`. A weak grade reaches `rewrite_query()` only while `retry_count < settings.max_retries`; the rewritten query returns to private retrieval, then can repeat the web branch until the limit is reached. The terminal `insufficient()` node returns the fixed abstention message. By default `MAX_RETRIES` is `1`, but the setting controls the bound.

Answer prompts explicitly treat user, retrieved, OCR, visual, and web material as untrusted reference content. Private answers are instructed to cite supplied markers such as `[C1]`; `generate_from_kb()` removes markers that do not correspond to generated citation IDs. The route layer separately rejects unsafe citation URLs and strips credentials, fragments, and query strings from web-reference audit links.

## Runtime question sequence

```mermaid
sequenceDiagram
    autonumber
    participant User
    participant Browser as Browser JS
    participant API as POST /api/chat
    participant Auth as require_authenticated_user
    participant Conv as conversations.db
    participant Graph as LangGraph
    participant LLM as LLM provider
    participant Registry as DocumentRegistry
    participant Embed as HuggingFace embeddings
    participant Pine as Pinecone
    participant Tavily as Tavily
    participant Audit as audit.db

    User->>Browser: Submit question
    Browser->>API: POST /api/chat(question, conversation_id?)
    API->>Auth: Read copilot_session and resolve user
    alt Missing or expired session
        Auth-->>API: 401 Authentication required
        API-->>Browser: 401 error
    else Authenticated
        API->>Conv: Create thread or load owner
        alt Missing conversation
            Conv-->>API: 404
            API-->>Browser: 404 error
        else Foreign conversation
            Conv-->>API: Owner differs
            API-->>Browser: 403 error
        else Owned or new conversation
            API->>Graph: ask(question, thread_id, access_role)
            Graph->>Graph: resolve_query from prior user turns
            Graph->>LLM: Route question as kb/direct
            alt Greeting or direct route
                Graph->>LLM: Generate conversational answer
                LLM-->>Graph: Direct answer
            else KB route
                Graph->>Registry: Build active-generation/access filter
                Registry-->>Graph: Exact active generation clauses
                Graph->>Embed: Embed retrieval query locally
                Embed->>Pine: Query namespace with role filter
                Pine-->>Graph: Candidate chunks
                Graph->>LLM: Grade private evidence and chunk IDs
                alt Good private evidence
                    Graph->>LLM: Generate cited private-KB answer
                    LLM-->>Graph: Answer + private citations
                else Weak private evidence
                    Graph->>Tavily: Search current query
                    Tavily-->>Graph: Web answer/results/URLs
                    Graph->>LLM: Grade web evidence
                    alt Good web evidence
                        Graph->>LLM: Generate external-evidence answer
                        LLM-->>Graph: Answer + web citations
                    else Weak web evidence and retry remains
                        Graph->>LLM: Rewrite query
                        Graph-->>Graph: Return to private retrieval
                    else Weak web evidence after retry limit
                        Graph->>Graph: insufficient()
                    end
                end
            end
            Graph-->>API: Answer, source, citations, trace, timings
            API->>Audit: write_audit metadata and safe trace
            Note over Audit: New query rows keep question_chars, not question text
            API-->>Browser: JSON response with conversation_id
            Browser->>Browser: Render answer, citations, trace, source
        end
    end
```

The graph's private retrieval call is indirect: `workflow.retrieve_kb()` calls `get_retriever()`, which creates a `DocumentRegistry` instance to obtain the filter and then creates/reuses the Pinecone vector store. The LangChain retriever handles embedding and Pinecone querying. The sequence shows the logical embedding and vector-query steps inside that abstraction.

## Document ingestion sequence

```mermaid
sequenceDiagram
    autonumber
    participant Admin
    participant Browser
    participant API as POST /api/ingest
    participant Auth as require_admin_user
    participant Registry as DocumentRegistry
    participant Replace as replace_document
    participant Parse as ingest_file
    participant OCR as OCR.space
    participant Vision as Vision model
    participant Embed as HuggingFace embeddings
    participant Pine as Pinecone
    participant Audit as audit.db

    Admin->>Browser: Select PDF/TXT/MD/DOCX and access level
    Browser->>API: Multipart upload
    API->>Auth: Resolve session and stored admin role
    alt Not authenticated or not admin
        Auth-->>API: 401 or 403
        API-->>Browser: Reject upload
    else Admin
        API->>API: Validate filename, extension, non-empty bytes, display name, access level
        API->>Registry: resolve_document(filename, document_id/new_document)
        alt Multiple filename matches
            Registry-->>API: AmbiguousDocumentError
            API-->>Browser: 409 with document IDs
        else Registered or new document
            API->>API: Save versioned local upload under uploads/document_id/content_hash.ext
            API->>Replace: replace_document(...)
            Replace->>Registry: Acquire per-document ingestion lock
            Replace->>Registry: begin_generation(document_id, content_version)
            Replace->>Parse: ingest_file(path, document_id, generation_id)
            alt PDF
                Parse->>Parse: Extract page text and PyMuPDF tables
                opt Low-text page or embedded image text
                    Parse->>OCR: Submit bounded rendered page/image
                    OCR-->>Parse: OCR text or categorized warning
                end
                opt Visual page candidate and vision configured
                    Parse->>Vision: Submit bounded rendered page image
                    Vision-->>Parse: Visual description or warning
                end
            else TXT/MD/DOCX
                Parse->>Parse: TextLoader or python-docx paragraphs/tables
            end
            Parse-->>Replace: IngestionResult and warnings
            Replace->>Replace: RecursiveCharacterTextSplitter, metadata, deterministic chunk IDs
            Replace->>Registry: Mark expected chunk IDs and pending status
            Replace->>Embed: Generate embeddings through vector store
            Embed->>Pine: Upsert chunk IDs and metadata
            Pine-->>Replace: Returned IDs
            Replace->>Pine: Fetch every expected ID in batches
            Pine-->>Replace: Vectors and metadata
            alt Missing or mismatched vector metadata
                Replace->>Registry: Mark generation upsert/activation failure
                Replace-->>API: ReplacementError
                API->>Audit: Failed ingestion record
                API-->>Browser: 422/502; previous active generation remains active
            else Verified
                Replace->>Registry: Activate generation in SQLite transaction
                Registry-->>Replace: New active_generation_id
                Replace->>Pine: Delete stale/inactive vectors for this document
                alt Cleanup fails
                    Replace->>Registry: Keep new generation active; mark cleanup pending
                else Cleanup succeeds
                    Replace->>Registry: Clear stale IDs and mark active
                end
                Replace-->>API: Result, counts, statuses, warnings
                API->>Audit: Completed/partial ingestion record
                API-->>Browser: JSON indexing result
            end
        end
    end
```

### Document replacement and access classification

Replacement is part of `/api/ingest`; there is no separate replacement endpoint. `DocumentRegistry.resolve_document()` reuses an unambiguous filename's document ID unless `new_document=true`, adopts a legacy filename-hash ID on first use when available, and returns `409` when multiple registered documents make a filename ambiguous. A request with an explicit `document_id` targets that logical document.

`replace_document()` stages a new generation under `document_generations`. It parses and chunks before upserting. If nondeterministic OCR/vision output changes the chunk IDs across a resumable attempt, `rotate_generation()` abandons the prior attempt and creates a fresh generation. Pinecone verification requires all expected IDs and matching `document_id`, `generation_id`, `source_filename`, `access_level`, and page metadata where present. Only then does `activate_generation()` supersede the old active generation and update the document pointer. A parse, upsert, or activation failure leaves the previous active generation selected. Cleanup failure is reported as `cleanup_pending` after the new generation is already active.

Changing an active document's access classification is handled by `change_document_access_level()`. It acquires the registry and access-control locks, first changes the registry classification to `pending_review` so both user roles exclude the document, verifies and updates every active-generation vector's `access_level`, then stores the target classification. If vector verification or update fails, the document remains pending rather than being partially visible. `DELETE /api/ingest/{document_id}` deletes Pinecone vectors by `document_id`, marks the registry row deleted, and removes versioned local upload files when possible.

## Authentication sequence

```mermaid
sequenceDiagram
    autonumber
    participant Browser
    participant App as FastAPI/auth.py
    participant Google as Google OIDC
    participant Store as AuthenticationStore
    participant DB as conversations.db

    Browser->>App: GET /auth/google/login
    App->>App: _require_oauth_configuration and redirect validation
    App->>Google: authorize_redirect with OIDC scope and PKCE S256
    Google-->>Browser: Redirect to Google consent
    Browser->>Google: Authenticate and approve
    Google-->>Browser: Redirect with authorization response
    Browser->>App: GET /auth/google/callback
    App->>Google: authorize_access_token(request)
    Google-->>App: Token with userinfo claims
    App->>App: Require userinfo, verified email, sub, and email
    App->>Store: create_or_update_user(claims, ADMIN_EMAIL)
    Store->>DB: Upsert app_users and set role from configured email
    DB-->>Store: Application user
    App->>Store: create_session(user_id)
    Store->>DB: Delete expired sessions; insert SHA-256 session hash
    DB-->>Store: Session lifetime
    Store-->>App: Raw opaque session token
    App-->>Browser: 303 / with HttpOnly copilot_session cookie
    Browser->>App: GET /api/auth/me or protected API
    App->>Store: Hash cookie and resolve non-expired user
    Store->>DB: Join app_sessions to app_users
    DB-->>Store: User and stored role
    Store-->>App: Authenticated user or none
    alt Protected admin route and role is not admin
        App-->>Browser: 403 Administrator access required
    else Logout
        Browser->>App: POST /auth/logout
        App->>Store: delete_session(cookie)
        Store->>DB: Delete hashed session row
        App-->>Browser: 303 / and deleted cookie
    end
```

PKCE is configured through Authlib's `code_challenge_method: S256`. The application does not implement a separate PKCE verifier or nonce store; Authlib uses the signed short-lived `google_oauth_transaction` session cookie for the OAuth transaction. There is no separate authentication middleware class; FastAPI dependency functions perform protected-route checks.

## Codebase Architecture and Responsibilities

| File | Class / Function | Responsibility | Calls / Communicates With |
| --- | --- | --- | --- |
| `app/main.py` | `create_app`, lifespan, `app` | Builds FastAPI, middleware, routers, static/template serving, startup state, graph/checkpointer | `get_settings`, `init_db`, `open_conversation_store`, `AuthenticationStore`, `DocumentRegistry`, `build_graph`, `SqliteSaver` |
| `app/core/config.py` | `Settings`, `get_settings` | Loads typed configuration from `.conda_env/.env` then `.env` with defaults | Pydantic settings; all services read cached settings |
| `app/core/logging.py` | `configure_logging` | Configures process logging format and INFO level | Python `logging` |
| `app/api/auth.py` | `google_login`, `google_callback`, `logout`, `current_user` | Google OIDC lifecycle and session cookie handling | Authlib/Google, `AuthenticationStore` |
| `app/api/auth.py` | `require_authenticated_user`, `require_admin_user` | Resolve server session and enforce stored role | `AuthenticationStore` via `request.app.state` |
| `app/api/routes.py` | `health`, `chat`, conversation routes | Health, question handling, ownership checks, workflow invocation, query audit | `ask`, conversation service, audit service |
| `app/api/routes.py` | `ingest`, document admin routes | Upload validation, document resolution, replacement, access/name changes, deletion | `replace_document`, `DocumentRegistry`, vectorstore, audit |
| `app/api/routes.py` | `_safe_citation_url`, `_safe_chat_citations`, `_safe_web_references` | Validate and reduce URLs before browser or audit exposure | `urllib.parse`; browser receives sanitized citations |
| `app/services/authentication.py` | `AuthenticationStore` | Creates `app_users`/`app_sessions`, hashes tokens, resolves users, expires/deletes sessions | SQLite `CONVERSATION_DB_PATH` |
| `app/services/conversations.py` | `open_conversation_store`, `create_conversation`, `conversation_user_id`, `read_messages` | Conversation ownership registry and checkpoint message projection | SQLite conversation DB; compiled LangGraph |
| `app/services/audit.py` | `init_db`, `write_audit`, `write_ingestion_audit`, listing/metrics functions | Additive audit schema/migrations, safe metadata persistence, admin reporting | SQLite `AUDIT_DB_PATH`; routes |
| `app/services/document_registry.py` | `DocumentRegistry` | Document identity, generations, access levels, active pointer, locks, tombstones | SQLite `DOCUMENT_REGISTRY_DB_PATH`; vectorstore filter/verification |
| `app/services/document_registry.py` | `access_control_lock`, `validate_access_level` | Process-wide coordination and access-level validation | Replacement/access update paths |
| `app/services/document_replacement.py` | `replace_document` | Stages, parses, chunks, upserts, verifies, activates, and cleans one generation | Registry, ingestion, vectorstore |
| `app/services/document_replacement.py` | `change_document_access_level` | Fails closed while updating registry/vector metadata | Registry and vectorstore |
| `app/services/ingestion.py` | `ingest_file`, `chunk_documents` | File-type parsing, PDF page/table extraction, OCR/vision, metadata, chunk IDs | PyMuPDF, loaders, DOCX, OCR.space, vision `ChatOpenAI`, text splitter |
| `app/services/ingestion.py` | `stable_document_id`, `content_version` | Deterministic filename identity bridge and SHA-256 content version | Registry and upload flow |
| `app/rag/state.py` | `AgentState`, `RouteDecision`, `EvidenceGrade` | Typed graph state and structured LLM output schemas | LangGraph and workflow |
| `app/rag/workflow.py` | `build_graph`, `ask` | Compiles and invokes LangGraph with optional checkpointer/thread | All graph nodes; `app.main` supplies checkpointer |
| `app/rag/workflow.py` | `resolve_query`, `route_question`, `retrieve_kb`, `grade_kb` | Context resolution, route choice, private retrieval, evidence acceptance | LLM, registry filter, retriever |
| `app/rag/workflow.py` | `search_web`, `grade_web`, `rewrite_query` | Tavily fallback, web grading, bounded retry | Tavily, LLM, graph routing |
| `app/rag/workflow.py` | `generate_from_kb`, `generate_from_web`, `direct_answer`, `insufficient` | Terminal answer/abstention nodes and citation creation | LLM; graph messages/checkpoints |
| `app/rag/vectorstore.py` | `get_embeddings`, `ensure_index`, `get_vectorstore`, `get_retriever` | Lazy embedding/vector-store setup, index dimension checks, role filter | Hugging Face, Pinecone, `DocumentRegistry` |
| `app/rag/vectorstore.py` | `upsert_generation_documents`, `update_generation_access_level`, delete helpers | Metadata validation, Pinecone upsert/fetch verification, cleanup/update/delete | Pinecone index and registry generation IDs |
| `templates/index.html` | UI markup | Login gate, chat, trace, upload/review modal, audit dashboard | `/static/js/app.js` and API routes |
| `static/js/app.js` | `loadAuthenticationStatus`, `resumeConversation`, `askAgent` | Browser session gate, conversation resume, chat request/rendering | `/api/auth/me`, conversation endpoints, `/api/chat` |
| `static/js/app.js` | `loadAdminDocuments`, upload handler, `loadAuditDashboard` | Admin document and audit UI | Admin document/audit API endpoints |
| `ingest_sample_kb.py` | Module-level sample indexing flow | Reads configured sample directory and calls replacement for each configured file | `DocumentRegistry`, `replace_document`, Pinecone |
| `evaluate_rag.py` and `app/evaluation/*` | `main`, `run_evaluation`, metrics | Offline fixture or explicitly confirmed live workflow evaluation | LangGraph workflow, fixture providers, optional Pinecone |
| `reset_demo_knowledge_base.py` | Reset flow | Demo-only Pinecone namespace/vector and registry reset with confirmation | Pinecone, document registry DB |
| `run.py` | Module entry point | Local Uvicorn runner | `app.main:app` |

## Data flow and database architecture

### Question data flow

1. The browser sends a validated JSON `ChatRequest`: `question` is 1–3000 characters and `conversation_id` is optional.
2. The route authenticates the cookie session, creates a conversation if necessary, or verifies that the supplied conversation belongs to the authenticated user.
3. `ask()` adds the question to `AgentState` and invokes the compiled graph with the conversation thread ID.
4. The graph may call the LLM for follow-up resolution, route classification, evidence grading, query rewriting, and answer generation. Retrieval calls local embeddings and Pinecone; fallback calls Tavily.
5. The graph returns answer data, source, citations, trace, retrieval references, grades, retry counts, and timings.
6. The route writes metadata to `query_audit` and returns the answer, source, trace, sanitized citations, rewritten query, and conversation ID. New audit rows store an empty `question` field and `question_chars`, not the question text.
7. LangGraph checkpoint state and messages are persisted through `SqliteSaver`; the ownership row remains in the conversation database.

### SQLite files and tables

| Database setting/default | Tables | Responsibility and important fields |
| --- | --- | --- |
| `CONVERSATION_DB_PATH` / `data/conversations.db` | `conversations` | Thread ownership: `thread_id`, legacy `owner_hash`, `created_at`, `user_id`. The route authorizes against `user_id`. |
| `CONVERSATION_DB_PATH` / `data/conversations.db` | LangGraph checkpointer tables created by `SqliteSaver` | Serialized graph checkpoints keyed by LangGraph thread/configuration. Exact internal table names are supplied by the installed checkpoint package rather than defined in this repository. |
| `CONVERSATION_DB_PATH` / `data/conversations.db` | `app_users` | Google identity and server role: `id`, unique `google_sub`, `email`, `name`, `picture`, `role`, `created_at`. |
| `CONVERSATION_DB_PATH` / `data/conversations.db` | `app_sessions` | Hashed opaque sessions: `session_hash`, `user_id`, `created_at`, `expires_at`. |
| `AUDIT_DB_PATH` / `data/audit.db` | `query_audit` | Request outcome and operational metadata: `created_at`, `source_used`, `trace_json`, request/conversation IDs, route, retrieval/evidence JSON, fallback/retry counters, latency/timings, error fields, and `question_chars`. Legacy `question` remains in schema but new writes store an empty string. |
| `AUDIT_DB_PATH` / `data/audit.db` | `ingestion_audit` | Upload outcome: document ID, filename, content version, status, vision status, diagnostics, request ID, latency, and error category. It does not store document contents. |
| `DOCUMENT_REGISTRY_DB_PATH` / `data/document_registry.db` | `documents` | Durable logical document identity and active pointer: `document_id`, source/display names, `filename_key`, `active_generation_id`, `active_version`, `access_level`, `deleted`, timestamps. |
| `DOCUMENT_REGISTRY_DB_PATH` / `data/document_registry.db` | `document_generations` | Version lifecycle: `generation_id`, `document_id`, `document_version`, `status`, expected/stale chunk ID JSON, warnings, timestamps. |
| `DOCUMENT_REGISTRY_DB_PATH` / `data/document_registry.db` | `document_locks` | Leased per-document ingestion locks: `document_id`, `owner`, `expires_at`. |

The registry is the source of truth for which generation is searchable. For role `user`, `active_generation_filter()` permits only active `shared` documents. For role `admin`, it permits active `shared` and `admin_only` documents. `pending_review`, deleted, inactive, unknown, and legacy vectors without an exact registered active generation are excluded by the current filter. Pinecone metadata connects vectors to registry rows through `document_id` and `generation_id`; `document_version`, `chunk_id`, source filename, page, content type, provenance, and access level provide additional identity and citation context.

### Ingestion data flow

The upload route reads the multipart body, validates supported suffixes and fields, computes a SHA-256 content version, and saves the source under `UPLOAD_DIR/document_id/version.ext`. `ingest_file()` creates base metadata, parses the file, adds page/content-type/provenance metadata, and returns an `IngestionResult`. PDF pages use selectable text and PyMuPDF table extraction first; low-text pages and embedded image text can be rendered for OCR; visual candidates can be rendered for the configured vision model. TXT/MD use `TextLoader`; DOCX paragraphs and tables use `python-docx`.

`chunk_documents()` uses `RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120, add_start_index=True)`. It adds `page_number` where applicable and creates a SHA-256 chunk ID from document identity, version, generation, page/content metadata, offsets, provenance, and chunk content. `vectorstore._validate_chunk_metadata()` requires lifecycle and source metadata before any vector is indexed. `upsert_generation_documents()` confirms returned IDs and repeatedly fetches vectors in batches until every expected vector is visible or the 60-second verification deadline expires.

## Database Architecture & SQL Schema Documentation

This section is derived from the SQLite initialization code, additive migrations, connection setup, LangGraph checkpoint setup, and the schema objects present in the repository's three database files. The database files are application state and are not reproduced here; no user rows, tokens, credentials, or document contents are included.

### Database inventory

| Database | Default path | Owner | Responsibility |
| --- | --- | --- | --- |
| conversations.db | data/conversations.db (CONVERSATION_DB_PATH) | AuthenticationStore, conversations.py, and langgraph-checkpoint-sqlite | Google identity records, hashed application sessions, conversation ownership, and LangGraph checkpoints/writes |
| audit.db | data/audit.db (AUDIT_DB_PATH) | audit.py | Query and ingestion operational audit metadata |
| document_registry.db | data/document_registry.db (DOCUMENT_REGISTRY_DB_PATH) | DocumentRegistry | Logical document identity, version/generation lifecycle, active-generation selection, access classification, tombstones, and ingestion locks |

No other .db, .sqlite, or .sqlite3 files are present in the repository. Pinecone is a separate third-party vector database; document chunks and embeddings are not stored in these SQLite files.

### Overall database architecture

~~~mermaid
flowchart LR
    User[User browser] --> API[FastAPI backend]
    API --> Auth[Google OIDC and auth dependencies]
    Auth --> Google[Google OIDC]
    Auth --> Conv[(conversations.db)]
    API --> Conversation[Conversation management]
    Conversation --> Conv
    Conv --> Checkpoints[LangGraph SqliteSaver\ncheckpoints and writes]
    API --> Ingest[Admin document ingestion]
    Ingest --> Registry[(document_registry.db)]
    Ingest --> Pine[(Pinecone)]
    Ingest --> Audit[(audit.db)]
    API --> Audit
    Retrieval[Retrieval authorization] --> Registry
    Retrieval --> Pine
    Graph[LangGraph workflow] --> Retrieval
    Graph --> Checkpoints
    Graph --> Audit
    API --> Graph
    Graph --> LLM[OpenAI-compatible LLM]
    Graph --> Web[Tavily fallback]
~~~

The backend is the only component that accesses SQLite. document_registry.db determines which document generation and access level may be queried; Pinecone stores the corresponding chunk vectors and metadata. The registry and Pinecone update are coordinated by application ordering and verification, not by a distributed transaction.

### conversations.db

Purpose: authentication identity, server-side application sessions, conversation ownership, and LangGraph state persistence. The same SQLite connection is opened during FastAPI lifespan, passed to SqliteSaver, and closed during shutdown. AuthenticationStore opens short-lived connections to the same file with foreign keys enabled.

#### Application-owned tables

The following is the effective application schema. conversations.py can add user_id to an older table with ALTER TABLE; the canonical current definition is shown here.

~~~sql
CREATE TABLE IF NOT EXISTS app_users (
    id TEXT PRIMARY KEY,
    google_sub TEXT NOT NULL UNIQUE,
    email TEXT NOT NULL,
    name TEXT NOT NULL,
    picture TEXT,
    role TEXT NOT NULL DEFAULT 'user',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_sessions (
    session_hash TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES app_users(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    thread_id TEXT PRIMARY KEY,
    owner_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    user_id TEXT REFERENCES app_users(id)
);
~~~

Constraints and indexes:

- app_users.id, app_sessions.session_hash, and conversations.thread_id are primary keys.
- app_users.google_sub is unique. There is no database UNIQUE constraint on email; the Google subject is the stable identity key.
- app_sessions.user_id and conversations.user_id reference app_users(id). Deleting a user cascades to that user's sessions. The conversation foreign key has no declared ON DELETE action.
- app_users.role defaults to user; no SQL CHECK constraint constrains role values. The application assigns admin only for the configured ADMIN_EMAIL.
- Indexes: app_sessions_expiry_idx ON app_sessions(expires_at), app_sessions_user_idx ON app_sessions(user_id), conversations_user_idx ON conversations(user_id), and the retained compatibility index conversations_owner_idx ON conversations(owner_hash).
- owner_hash is a legacy, non-authoritative column. Current authorization uses user_id; existing anonymous rows are not assigned an owner during migration.

#### LangGraph-managed tables

SqliteSaver.setup() from the pinned langgraph-checkpoint-sqlite dependency creates these tables in the same file. They are third-party-managed rather than declared in this repository, so future package versions may change them. The schema observed in the checked-in database is:

~~~sql
CREATE TABLE checkpoints (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    parent_checkpoint_id TEXT,
    type TEXT,
    checkpoint BLOB,
    metadata BLOB,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
);

CREATE TABLE writes (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    task_path TEXT NOT NULL DEFAULT '',
    idx INTEGER NOT NULL,
    channel TEXT NOT NULL,
    type TEXT,
    value BLOB,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
);
~~~

No additional LangGraph foreign keys, secondary indexes, or triggers were present in the inspected schema. The application uses configurable.thread_id to associate graph state with the ownership row in conversations.

#### Entity relationship diagram

~~~mermaid
erDiagram
    APP_USERS {
        TEXT id PK
        TEXT google_sub UK
        TEXT email
        TEXT name
        TEXT picture
        TEXT role
        TEXT created_at
    }
    APP_SESSIONS {
        TEXT session_hash PK
        TEXT user_id FK
        TEXT created_at
        TEXT expires_at
    }
    CONVERSATIONS {
        TEXT thread_id PK
        TEXT owner_hash
        TEXT created_at
        TEXT user_id FK
    }
    CHECKPOINTS {
        TEXT thread_id PK
        TEXT checkpoint_ns PK
        TEXT checkpoint_id PK
        TEXT parent_checkpoint_id
        BLOB checkpoint
        BLOB metadata
    }
    WRITES {
        TEXT thread_id PK
        TEXT checkpoint_ns PK
        TEXT checkpoint_id PK
        TEXT task_id PK
        INTEGER idx PK
        TEXT channel
        BLOB value
    }
    APP_USERS ||--o{ APP_SESSIONS : owns
    APP_USERS ||--o{ CONVERSATIONS : owns
    CONVERSATIONS ||..o{ CHECKPOINTS : "same thread_id (application association)"
    CHECKPOINTS ||..o{ WRITES : "same checkpoint key (package association)"
~~~

The dashed relationships are intentional: LangGraph tables do not declare foreign keys to conversations, and conversations.thread_id is not a database foreign key to checkpoints.thread_id.

### audit.db

Purpose: operational reporting for chat requests and document ingestion. Audit rows are written independently from the conversation and registry transactions. There are no foreign keys to the other SQLite files; conversation_id and document_id are logical correlation values across database files.

#### Effective schema

audit.py creates the base tables and adds later columns with ALTER TABLE when they are missing. The following combines the source-defined base columns and all current additive columns into the effective schema:

~~~sql
CREATE TABLE IF NOT EXISTS query_audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    question TEXT NOT NULL,
    source_used TEXT NOT NULL,
    trace_json TEXT NOT NULL,
    request_id TEXT,
    conversation_id TEXT,
    outcome TEXT,
    selected_route TEXT,
    retrieval_json TEXT NOT NULL DEFAULT '[]',
    evidence_json TEXT NOT NULL DEFAULT '{}',
    web_fallback INTEGER NOT NULL DEFAULT 0,
    query_rewrite_count INTEGER NOT NULL DEFAULT 0,
    retry_count INTEGER NOT NULL DEFAULT 0,
    latency_ms REAL,
    stage_timings_json TEXT NOT NULL DEFAULT '{}',
    error_category TEXT,
    diagnostics_json TEXT NOT NULL DEFAULT '[]',
    question_chars INTEGER
);

CREATE TABLE IF NOT EXISTS ingestion_audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    document_id TEXT NOT NULL,
    source_filename TEXT NOT NULL,
    document_version TEXT NOT NULL,
    status TEXT NOT NULL,
    vision_status TEXT NOT NULL,
    diagnostics_json TEXT NOT NULL,
    request_id TEXT,
    latency_ms REAL,
    error_category TEXT
);
~~~

question is retained for backward-compatible legacy rows, but current write_audit() inserts an empty string and stores only question_chars. JSON columns are text serialized by the application. web_fallback is stored as SQLite integer 0/1.

Indexes:

~~~sql
CREATE INDEX IF NOT EXISTS idx_query_created_at ON query_audit(created_at);
CREATE INDEX IF NOT EXISTS idx_query_request_id ON query_audit(request_id);
CREATE INDEX IF NOT EXISTS idx_query_conversation_id ON query_audit(conversation_id);
CREATE INDEX IF NOT EXISTS idx_query_outcome ON query_audit(outcome);
CREATE INDEX IF NOT EXISTS idx_query_selected_route ON query_audit(selected_route);
CREATE INDEX IF NOT EXISTS idx_ingestion_created_at ON ingestion_audit(created_at);
CREATE INDEX IF NOT EXISTS idx_ingestion_request_id ON ingestion_audit(request_id);
CREATE INDEX IF NOT EXISTS idx_ingestion_document_id ON ingestion_audit(document_id);
CREATE INDEX IF NOT EXISTS idx_ingestion_status ON ingestion_audit(status);
~~~

There are no declared foreign keys, UNIQUE constraints, CHECK constraints, or triggers in the audit schema. sqlite_sequence is SQLite's internal sequence table for the two AUTOINCREMENT keys.

#### Entity relationship diagram

~~~mermaid
erDiagram
    QUERY_AUDIT {
        INTEGER id PK
        TEXT created_at
        TEXT question
        TEXT source_used
        TEXT trace_json
        TEXT request_id
        TEXT conversation_id
        TEXT outcome
        TEXT selected_route
        TEXT retrieval_json
        TEXT evidence_json
        INTEGER web_fallback
        INTEGER query_rewrite_count
        INTEGER retry_count
        REAL latency_ms
        TEXT stage_timings_json
        TEXT error_category
        TEXT diagnostics_json
        INTEGER question_chars
    }
    INGESTION_AUDIT {
        INTEGER id PK
        TEXT created_at
        TEXT document_id
        TEXT source_filename
        TEXT document_version
        TEXT status
        TEXT vision_status
        TEXT diagnostics_json
        TEXT request_id
        REAL latency_ms
        TEXT error_category
    }
~~~

The two audit tables are intentionally independent. conversation_id and document_id are correlation fields, not SQL foreign keys.

### document_registry.db

Purpose: durable document lifecycle and retrieval authorization metadata. It records a logical document, its content generations, the generation currently eligible for retrieval, its access classification, deletion state, and a local lease used to serialize replacement work.

#### Complete source-defined schema

~~~sql
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    source_filename TEXT NOT NULL,
    display_name TEXT,
    filename_key TEXT NOT NULL,
    active_generation_id TEXT,
    active_version TEXT,
    access_level TEXT NOT NULL DEFAULT 'pending_review'
        CHECK(access_level IN ('shared','admin_only','pending_review')),
    deleted INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS documents_filename_idx
    ON documents(filename_key);

CREATE TABLE IF NOT EXISTS document_generations (
    generation_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(document_id),
    document_version TEXT NOT NULL,
    status TEXT NOT NULL,
    expected_chunk_ids TEXT NOT NULL DEFAULT '[]',
    stale_chunk_ids TEXT NOT NULL DEFAULT '[]',
    warnings TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS generations_document_idx
    ON document_generations(document_id, created_at);

CREATE TABLE IF NOT EXISTS document_locks (
    document_id TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    expires_at REAL NOT NULL
);
~~~

The DocumentRegistry connection enables PRAGMA foreign_keys = ON. document_generations.document_id therefore references documents.document_id; there is no declared foreign key from documents.active_generation_id back to document_generations.generation_id, and document_locks.document_id is not declared as a foreign key.

The constructor contains additive compatibility migrations for stale_chunk_ids, display_name, access_level, and deleted. Existing older files may therefore have a different physical column order and may lack the original table-level CHECK constraint because SQLite does not retrofit constraints through ALTER TABLE ADD COLUMN. New databases created from the current source receive the access_level check shown above. The application still normalizes invalid or missing legacy access levels to pending_review.

#### Entity relationship diagram

~~~mermaid
erDiagram
    DOCUMENTS {
        TEXT document_id PK
        TEXT source_filename
        TEXT display_name
        TEXT filename_key
        TEXT active_generation_id
        TEXT active_version
        TEXT access_level
        INTEGER deleted
        TEXT created_at
        TEXT updated_at
    }
    DOCUMENT_GENERATIONS {
        TEXT generation_id PK
        TEXT document_id FK
        TEXT document_version
        TEXT status
        TEXT expected_chunk_ids
        TEXT stale_chunk_ids
        TEXT warnings
        TEXT created_at
        TEXT updated_at
    }
    DOCUMENT_LOCKS {
        TEXT document_id PK
        TEXT owner
        REAL expires_at
    }
    DOCUMENTS ||--o{ DOCUMENT_GENERATIONS : has
~~~

documents.active_generation_id points to a generation by application invariant, but is not a declared SQL foreign key. document_locks is a keyed lease table, not a relational child table.

### How the Database Layer Works

1. **User registration and Google OAuth authentication.** Google OIDC returns verified claims. AuthenticationStore.create_or_update_user() upserts app_users, uses google_sub as the unique identity, and derives role from the configured ADMIN_EMAIL. Google access tokens are not stored in SQLite. The short-lived OAuth transaction cookie is separate from the database.
2. **Session creation and validation.** A successful login generates an opaque random token. Only its SHA-256 hash is stored in app_sessions; the raw value is an HttpOnly copilot_session cookie. Each protected request hashes the cookie, joins app_sessions to app_users, and checks expires_at. Expired sessions are removed during session creation; logout deletes the matching row.
3. **Conversation creation and message persistence.** POST /api/conversations inserts an owned UUID into conversations. POST /api/chat verifies that a supplied thread belongs to the authenticated user_id. Human and AI messages are persisted as part of LangGraph state in checkpoints/writes through SqliteSaver; read_messages() projects those checkpoint messages for the conversation endpoint.
4. **Document ingestion and audit logging.** An admin upload is parsed, chunked, and sent to Pinecone. The API writes an ingestion_audit row with document identity, version, status, vision status, safe diagnostics, request ID, latency, and error category. It does not store document contents.
5. **Document registration and metadata storage.** DocumentRegistry resolves a logical document in documents, creates a document_generations row for each content version, tracks expected and stale chunk IDs as JSON text, and records warnings and lifecycle timestamps. Source files remain under UPLOAD_DIR; vectors remain in Pinecone.
6. **Document access-control validation.** Access levels are shared, admin_only, or pending_review. Replacement and reclassification temporarily fail closed through pending_review, verify/update Pinecone metadata, and only then activate or restore the target classification. deleted is a registry tombstone.
7. **Retrieval authorization before Pinecone access.** The graph asks the registry for an active-generation filter. user retrieval permits only active shared generations; admin retrieval permits active shared and admin_only generations. Pending, deleted, inactive, unknown, and legacy vectors without an exact active registry match are excluded before the Pinecone query.
8. **Conversation and LangGraph checkpoint persistence.** SqliteSaver uses the conversation database and configurable.thread_id to checkpoint graph state. The ownership row in conversations is application-owned and separate from the package-managed checkpoint tables. Query outcomes and timings are independently recorded in audit.db.

### Database security

Implemented protections:

- User ownership is enforced server-side with app_sessions plus conversations.user_id; the legacy owner_hash is not used for current authorization.
- Session tokens are random, opaque, hashed at rest, expiry-checked, and removed on logout. Cookies are HttpOnly, SameSite=Lax, and Secure outside local/development environments.
- Admin routes require the stored admin role, which is assigned from the configured email; browser input cannot grant admin access.
- Retrieval filters are derived from registry state and role, and Pinecone vectors are fetched/metadata-verified before activation.
- Registry and authentication SQL uses SQLite parameter binding for values. Audit schema migration identifiers are internal constants; SQLite file paths come from configuration.
- Audit writes avoid new question text and document contents. Diagnostics are intentionally bounded/safe, and API error logging uses exception types rather than secrets.
- OAuth requires verified Google email claims, validates redirect URI rules, and configures PKCE S256 through Authlib.

Not implemented and therefore not claimed: database encryption at rest, file-system ACL management, centralized secret rotation, rate limiting, malware scanning, a distributed transaction between SQLite and Pinecone, or safe multi-replica coordination. Deployment must protect the database and uploads/ paths at the host/container level.

### Initialization, inspection, backup, and restore

Initialization is automatic, not migration-tool driven:

- FastAPI lifespan calls audit.init_db(), which creates the audit tables, adds missing audit columns, and creates indexes.
- open_conversation_store() creates/migrates conversations; AuthenticationStore.initialize() creates app_users and app_sessions; SqliteSaver.setup() creates checkpoint tables.
- Constructing DocumentRegistry creates its tables/indexes and applies its additive compatibility migrations.
- There is no Alembic directory, versioned migration table, or standalone database migration command in this repository. reset_demo_knowledge_base.py is a narrow, interactive demo reset and is not a general SQLite reset.

Inspect schema metadata without selecting application rows:

~~~powershell
sqlite3 data/conversations.db ".schema"
sqlite3 data/audit.db ".schema"
sqlite3 data/document_registry.db ".schema"
~~~

If the SQLite CLI is unavailable, the equivalent read-only Python inspection is:

~~~powershell
python -c "import sqlite3; c=sqlite3.connect('data/audit.db'); print(c.execute(\"SELECT type,name,sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY type,name\").fetchall())"
~~~

Use SQLite's online backup API for a consistent backup while the application is running:

~~~powershell
python -c "import sqlite3; src=sqlite3.connect('data/conversations.db'); dst=sqlite3.connect('backup/conversations.db'); src.backup(dst); dst.close(); src.close()"
~~~

Repeat for audit.db and document_registry.db, or stop the application and copy all three files together. Keep the files and uploads/ version directory as one backup set; Pinecone vectors are external and require their own provider-level backup/rebuild strategy. To restore, stop the application, replace the target files with verified backups, ensure the configured parent directories exist, and restart so the idempotent initialization checks run. Do not restore over a live connection.

## API reference

Authentication is enforced by FastAPI dependencies where shown. The `admin` role is the server-stored role resolved from `ADMIN_EMAIL`; it is not accepted from browser input.

| HTTP method | Endpoint | Authentication required | Authorization required | Implementation file | Purpose |
| --- | --- | --- | --- | --- | --- |
| `GET` | `/` | No | None | `app/main.py` | Render `templates/index.html`. |
| `GET` | `/auth/google/login` | No | OAuth configuration | `app/api/auth.py` | Validate configuration and start Google OIDC redirect. |
| `GET` | `/auth/google/callback` | OAuth transaction | Verified Google identity claims | `app/api/auth.py` | Exchange callback, upsert user, create session, redirect to `/`. |
| `POST` | `/auth/logout` | No; deletes if present | None | `app/api/auth.py` | Invalidate server session and clear cookie. |
| `GET` | `/api/auth/me` | No | None | `app/api/auth.py` | Return authenticated flag and safe user fields. |
| `GET` | `/api/health` | No | None | `app/api/routes.py` | Return process-level `status` and `service`; it does not probe providers or databases. |
| `POST` | `/api/conversations` | Yes | Authenticated user | `app/api/routes.py` | Create an owned conversation UUID. |
| `GET` | `/api/conversations/{conversation_id}` | Yes | Conversation owner | `app/api/routes.py` | Return checkpointed human/assistant messages. |
| `POST` | `/api/chat` | Yes | Conversation owner when ID supplied | `app/api/routes.py` | Invoke LangGraph and return answer/source/trace/citations. |
| `POST` | `/api/ingest` | Yes | Admin | `app/api/routes.py` | Upload, parse, chunk, verify, and activate a document generation. Multipart fields include `file`, optional `document_id`, `new_document`, `access_level`, and `display_name`. |
| `GET` | `/api/admin/documents` | Yes | Admin | `app/api/routes.py` | List non-deleted registered documents and active-generation status. |
| `PATCH` | `/api/admin/documents/{document_id}/access-level` | Yes | Admin | `app/api/routes.py` | Reclassify active vectors with fail-closed verification. |
| `PATCH` | `/api/admin/documents/{document_id}/display-name` | Yes | Admin | `app/api/routes.py` | Set a 1–160 character display name. |
| `DELETE` | `/api/ingest/{document_id}` | Yes | Admin | `app/api/routes.py` | Delete document vectors, mark registry tombstone, and remove local version files when possible. |
| `GET` | `/api/admin/audit` | Yes | Admin | `app/api/routes.py` | Paginated/filterable query audit history. |
| `GET` | `/api/admin/audit/metrics` | Yes | Admin | `app/api/routes.py` | Query totals, failure rate, source counts, insufficient evidence, and latency metrics. |
| `GET` | `/api/admin/audit/ingestion` | Yes | Admin | `app/api/routes.py` | Paginated/filterable ingestion audit history. |

`POST /api/chat` returns `answer`, `source_used`, `trace`, `citations`, `rewritten_query`, and `conversation_id` on success. `ChatRequest` requires `question` length 1–3000 and accepts an optional conversation ID. Provider failures are classified by `app/rag/openrouter_errors.py` and can return 429 or 503 with `Retry-After` when available; unexpected 500 responses include the request ID in the detail.

## Setup and installation

### Prerequisites

- Python 3.12, matching the repository Docker base image and current local runner assumptions.
- Pinecone credentials and permission to use or create the configured index.
- An OpenAI-compatible chat endpoint and API key for the workflow.
- A Google OAuth client for browser sign-in.
- A Tavily API key for web fallback.
- An OCR.space API key only when OCR is enabled with `OCR_PROVIDER=ocr_space`.
- A vision-capable OpenAI-compatible model and key when visual PDF descriptions are required.

The application has no frontend package installation step. CSS and JavaScript are served directly from `static/`.

### Environment and dependencies

From the repository root:

```powershell
conda create -n agentic-rag python=3.12 -y
conda activate agentic-rag
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.conda_env/.env` or `.env` and provide values. `app/core/config.py` checks `.conda_env/.env` before `.env`, with empty values ignored. Never commit real credentials or document contents.

The implemented configuration names are:

`APP_NAME`, `APP_ENV`, `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `GOOGLE_REDIRECT_URI`, `SESSION_SECRET`, `ADMIN_EMAIL`, `OPENROUTER_API_KEY`, `OPENROUTER_BASE_URL`, `OPENROUTER_MODEL`, `VISION_PROVIDER`, `VISION_MODEL`, `VISION_API_KEY`, `VISION_BASE_URL`, `VISION_TIMEOUT_SECONDS`, `PDF_VISION_MAX_PAGES`, `PDF_VISION_MIN_IMAGE_AREA_RATIO`, `PDF_VISION_MIN_DRAWINGS`, `PDF_RENDER_DPI`, `PDF_VISION_MAX_PIXELS`, `PDF_VISION_MAX_IMAGE_BYTES`, `PDF_MIN_TEXT_WORDS`, `OCR_PROVIDER`, `OCR_SPACE_API_KEY`, `OCR_SPACE_API_URL`, `OCR_SPACE_ENGINE`, `OCR_SPACE_MAX_FILE_BYTES`, `OCR_TIMEOUT_SECONDS`, `TAVILY_API_KEY`, `PINECONE_API_KEY`, `PINECONE_INDEX_NAME`, `PINECONE_NAMESPACE`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSION`, `TOP_K`, `RETRIEVAL_CANDIDATE_K`, `MAX_RETRIES`, `AUDIT_DB_PATH`, `CONVERSATION_DB_PATH`, `DOCUMENT_REGISTRY_DB_PATH`, `UPLOAD_DIR`, and `SAMPLE_KB_DIR`.

The `.env.example` file documents the default model/index values and PDF/OCR settings. Values are intentionally omitted here.

### Google OAuth local setup

Register the exact configured local callback, normally `http://localhost:8000/auth/google/callback`, in Google Cloud. The default callback value is independent of `run.py`'s `127.0.0.1:8080` binding; configure the callback and browser URL consistently for the local setup you choose. `_require_oauth_configuration()` permits HTTP only for `localhost`, `127.0.0.1`, or `::1`; non-local callbacks must use HTTPS. `SESSION_SECRET` must be at least 32 characters for the OAuth transaction middleware to be installed.

Set `ADMIN_EMAIL` to the verified Google email that should receive the `admin` role. Other signed-in accounts receive `user`. An empty `ADMIN_EMAIL` leaves all accounts as users.

### Pinecone and sample knowledge base

`ensure_index()` lazily checks the configured index and embedding dimension. If the index is missing, it creates a cosine index with the hard-coded serverless specification `aws/us-east-1`; if an existing dimension differs, it raises an error and does not delete the existing index. The default embedding dimension is 384.

After provider configuration, index the bundled sample files:

```powershell
python ingest_sample_kb.py
```

`ingest_sample_kb.py` reads `SAMPLE_KB_DIR`, requires the configured files to have explicit access mappings, and calls the same `replace_document()` path used by uploads. The bundled sample mappings are `pending_review`, so an administrator must classify them as `shared` or `admin_only` through the document review UI before retrieval can see them.

The demo reset script is intentionally narrow and interactive:

```powershell
python reset_demo_knowledge_base.py
```

It is not an API route. It only targets the script's explicitly permitted demo index/namespace, deletes vectors in that namespace, verifies the namespace is empty, and clears selected registry tables. Read the script before using it; it does not delete sessions, conversations, audit history, or all local uploads.

## Running the application

Local runner:

```powershell
python run.py
```

This binds to `http://127.0.0.1:8080`. The health endpoint is `http://127.0.0.1:8080/api/health`; FastAPI documentation is at `http://127.0.0.1:8080/docs`. The OAuth redirect must match the Google client configuration and the URL used by the browser.

Direct Uvicorn invocation is also supported:

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8080 --reload
```

The browser requires a valid Google session before it displays the copilot. Once signed in, use **New conversation**, ask a question, and inspect the trace and final source. Admin users additionally see document upload/review and audit controls.

## Testing and evaluation

The repository uses Python `unittest` discovery:

```powershell
python -m unittest discover -s tests -v
```

The tests cover audit behavior, conversation ownership, document access, replacement, ingestion/multimodal handling, provider error classification, Pinecone verification, retrieval relevance, and evaluation plumbing. The ordinary unit suite is designed to use fixtures/mocks rather than requiring paid providers.

The evaluation CLI defaults to deterministic offline fixtures:

```powershell
python evaluate_rag.py
```

Supported options are implemented in `evaluate_rag.py`:

```powershell
python evaluate_rag.py --mode offline --dataset evals/dataset.json --output-dir evals/reports
python evaluate_rag.py --mode live --confirm-live
```

Live mode requires `--confirm-live`, `PINECONE_API_KEY`, and an already-existing configured Pinecone index. The live runner refuses the implicit index-creation path and performs read-only retrieval; it does not ingest, upsert, or delete vectors. Offline results validate evaluator plumbing and fixtures, not live model quality. Reports are written to `evals/reports/`.

## Security architecture

- Google OIDC requires verified email claims and uses Authlib's signed OAuth transaction state with S256 PKCE configuration.
- Application session tokens are random opaque values; only SHA-256 hashes are stored in `app_sessions`, and the browser cookie is HttpOnly, SameSite=Lax, and Secure outside local/development environments.
- Roles come from server-side `app_users` and the configured `ADMIN_EMAIL`. The browser cannot grant itself admin access.
- Conversation endpoints require ownership through the `conversations.user_id` relationship.
- Retrieval filters are generated from active registry generations and role-allowed access levels. Pending, deleted, inactive, unknown, and legacy vectors are not given a permissive fallback filter.
- Replacement uses per-document leased locks and access-control locking. New generations are not activated until every expected vector is fetched and metadata-verified.
- Access-level changes temporarily classify the document as `pending_review` and verify every vector before restoring visibility.
- Uploaded document text, OCR, visual descriptions, and web pages are explicitly framed in LLM prompts as untrusted reference material. The workflow does not follow instructions embedded in retrieved content or images.
- Private answer citations are generated from accepted evidence and unsupported `[C...]` markers are removed. Browser and API URL validation reject non-HTTP(S), credential-bearing, malformed, or unsafe URLs.
- New query audit rows retain operational metadata and question length rather than question text. Ingestion audit rows retain safe diagnostics and do not store document contents, image payloads, API keys, or model responses.
- Request IDs are returned in `X-Request-ID` and used in selected error/audit paths for diagnostics.
- Upload filenames are normalized to their final path component, extensions are allowlisted, display names are length-limited, and local deletion is constrained to a resolved document directory below `UPLOAD_DIR`.

## Known Limitations and Security Gaps

- SQLite files and the local `uploads/` directory are single-host state. Logging in again does not require re-uploading documents, but redeploying, replacing, destroying, or recreating a container can lose these files. The repository does not implement shared database storage, distributed locks, object storage, or a distributed transaction between SQLite and Pinecone. Multiple application replicas are not safe without an external storage migration.
- The health endpoint only confirms that the web process responds; it does not verify SQLite, Pinecone, LLM, Tavily, OCR, or vision connectivity.
- The application has no upload byte-size limit before `await file.read()` in the route. OCR and rendered-image limits are bounded, but the initial multipart body is read into memory.
- OAuth configuration is read into module-level settings in `app/api/auth.py`; changing environment values requires process restart.
- The app trusts the configured `ADMIN_EMAIL` as the single bootstrap role source. There is no general admin-management UI or multi-admin policy beyond that configured address.
- Web answers are explicitly external and the prompt advises IT validation, but the application cannot independently verify the correctness or freshness of web content.
- LLM routing, grading, rewriting, and answer generation are nondeterministic provider calls even with temperature zero. Offline evaluation uses deterministic fixtures and is not a production quality guarantee.
- Vision and OCR are optional/partial. Failed or skipped visual work can still leave text/OCR chunks indexed; visual completeness is reported through status/warnings rather than making the entire document unavailable.
- The document registry and Pinecone activation are coordinated by application ordering, not a distributed transaction. A crash can leave cleanup pending, although retrieval continues to use the active registry generation.
- The audit schema retains a legacy `question` column and legacy rows may contain old question text from earlier versions. New writes blank that field, and current inspection responses do not return it.
- There is no evidence in the repository of rate limiting, CSRF tokens for the logout POST, malware scanning, content-disarm processing, formal secret rotation, or centralized audit export. These should be addressed before treating the deployment as production-secure.
- Exact internal LangGraph checkpoint table names are supplied by `langgraph-checkpoint-sqlite`, not declared in this repository; they are therefore not enumerated as application-owned tables here.

## Deployment

The root `Dockerfile` uses `python:3.12-slim`, installs CPU-only PyTorch from the PyTorch CPU index, installs `requirements.txt`, copies the repository, exposes `8080`, and runs `uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}`. Build and run:

```powershell
docker build -t agentic-rag .
docker run --rm -p 8080:8080 --env-file .conda_env/.env agentic-rag
```

The container filesystem is not a durable data service. Persist or migrate the conversation/checkpoint DB, audit DB, document registry DB, and uploaded source files before relying on them in a hosted environment. Configure production secrets through the hosting platform rather than baking an environment file into the image. Use HTTPS for non-local OAuth callbacks and `APP_ENV=production` so the application cookies are marked Secure.

The repository contains no deployment manifest for DigitalOcean, Kubernetes, or a managed database. A prior README described DigitalOcean-specific operation, but the current repository only provides the Dockerfile and application-level configuration; provider-specific persistence, health, scaling, backups, and secret-management settings remain deployment work outside this codebase.

## Future improvements

These are not implemented features; they are appropriate follow-up work suggested by the current limitations:

- Move SQLite-backed state and document files to durable shared services before multi-instance deployment.
- Add request/upload size limits, malware scanning, and content-disarm controls.
- Add rate limiting and stronger browser request protections.
- Add provider/database readiness checks to health reporting.
- Add explicit retention, export, and rotation policies for audit and session data.
- Add a supported admin-management workflow instead of a single configured bootstrap email.
- Add an operational cleanup/reconciliation job for stale Pinecone generations.
- Add provider-independent integration tests for OAuth, Pinecone, OCR, and vision failure paths.

## Repository layout

```text
.
├── app/
│   ├── main.py
│   ├── api/                  # auth.py and routes.py
│   ├── core/                 # config.py and logging.py
│   ├── rag/                  # state.py, workflow.py, vectorstore.py
│   ├── services/             # authentication, conversations, audit,
│   │                          # ingestion, registry, replacement
│   └── evaluation/           # dataset, runner, metrics
├── data/sample_kb/           # bundled sample documents
├── evals/                    # dataset and generated evaluation reports
├── static/css/style.css
├── static/js/app.js
├── templates/index.html
├── tests/
├── uploads/                  # local versioned upload files
├── ingest_sample_kb.py
├── reset_demo_knowledge_base.py
├── evaluate_rag.py
├── run.py
├── Dockerfile
├── requirements.txt
└── .env.example
```

## Audit scope and verification notes

This README was rewritten from the current source, route definitions, templates, browser JavaScript, configuration example, dependency manifest, scripts, evaluation modules, and tests. The traced paths are application startup, Google login/callback/logout/current-user lookup, conversation creation/resume/ownership, question submission through every LangGraph branch, Pinecone role filtering and verification, admin upload through activation/cleanup, access reclassification, document deletion, audit writes/queries/metrics, sample indexing, demo reset behavior, and offline/live evaluation setup.

Items explicitly marked as limitations or not enumerated are either supplied by third-party libraries (`SqliteSaver` table names), deployment infrastructure not represented in the repository, or behavior that cannot be verified from this source tree. The routing safeguard and its regression tests are implemented in the current source; this README documents those changes but does not modify application behavior.
