# FashionMania

> A personalised fashion recommendation platform that learns **what suits you** from your own photos and **what you're drawn to** from a Pinterest board, then searches online catalogues for clothing that satisfies both.

---

## 1. About the app

### The problem

Most fashion recommenders either say "people who bought this also bought that" (collaborative filtering) or "here's what's trending" (popularity). Neither answers the two questions that actually matter when choosing clothes:

1. **Does this look good on *me*?** Depends on colouring, proportions, silhouette and the cuts you've historically worn well.
2. **Is this the *style* I want?** Depends on aesthetic taste, which is hard to describe in words but easy to show with pictures.

### The idea

FashionMania takes two visual inputs and treats them as two different signals:

| Input | Signal it provides | Question it answers |
| --- | --- | --- |
| **Your photos** (outfits you wear and look good in) | *Personal fit* | What suits me? |
| **A Pinterest board** (images you're inspired by) | *Aesthetic target* | What do I want to look like? |

It then crawls fashion retailers and catalogues, embeds every product image, and ranks products by how well they satisfy **both** signals at once.

### What makes it ML/DL-centric

The intelligence is in learned models, not in prompting an LLM or hand-written rules:

- A **visual encoder** (CLIP / fashion-tuned ViT) turns images into embeddings.
- A **personal preference model** learns a representation of "what suits this user" from their photos and their like/dislike feedback.
- An **aesthetic model** learns a representation of the style in the Pinterest board (clustering and attention pooling over the board's embeddings).
- A **fusion network** combines the two into a single query representation.
- A **ranker** (learned, trained on feedback) re-orders candidates retrieved by vector search.

LLMs are optional tooling at most (e.g. generating readable explanations). They are never in the recommendation path.

### Core user flow

```
1. Sign up and consent to image use
2. Upload personal photos            ──┐
3. Link / upload a Pinterest board  ──┤──► background processing
                                       │    (validate → embed → build profile)
4. Get ranked recommendations  ◄──────┘
5. Like / dislike / save  ──► feedback stored ──► used for future training
```

### Scope

**In scope (v1):** web app, image upload, Pinterest board ingestion, product catalogue ingestion, embedding-based retrieval, learned ranking, feedback capture, experiment tracking, model evaluation.

**Out of scope (v1):** native mobile apps, virtual try-on, checkout or payments, real-time online learning, multi-tenant production scale.

---

## 2. Requirements

### Functional

| ID | Requirement |
| --- | --- |
| FR1 | Users can register and manage a profile. |
| FR2 | Users can upload personal photographs. |
| FR3 | Users can supply a Pinterest board (or upload a reference collection). |
| FR4 | The system extracts visual features from all images. |
| FR5 | The system builds a personal-fit representation and an aesthetic representation. |
| FR6 | The system maintains a searchable clothing catalogue sourced from the web. |
| FR7 | The system produces personalised, ranked recommendations. |
| FR8 | Users can like, dislike and save recommendations. |
| FR9 | Feedback updates the user's preferences. |
| FR10 | Researchers can evaluate and compare model versions. |

### Non-functional → architectural implication

| Requirement | Implication |
| --- | --- |
| **Privacy** (personal photos) | Private object storage, signed URLs, consent, deletion |
| **Reliability** | Job states, retries, controlled failure behaviour |
| **Maintainability** | Separate application code from ML code |
| **Reproducibility** | Version models, datasets and experiments |
| **Scalability** | Never run model inference inside an API request |
| **Performance** | Precompute and cache embeddings; ANN retrieval |
| **Extensibility** | Swappable encoders and rankers behind stable interfaces |

---

## 3. System architecture

The design is organised in three levels, decided in this order:

1. **Application architecture**: how the software system is structured.
2. **Data/ML architecture**: how information flows through the ML pipeline.
3. **Model architecture**: the learning algorithms themselves.

### 3.1 Container view

```mermaid
flowchart TB
    User([User / Research participant])

    subgraph Presentation
        FE[React web app]
    end

    subgraph Application
        API[FastAPI modular monolith]
        subgraph Modules
            M1[Users & access]
            M2[Catalogue]
            M3[Jobs]
            M4[Recommendations]
            M5[Feedback]
        end
    end

    subgraph Background
        Q[(Redis task queue)]
        W[Python ML worker<br/>Celery + PyTorch]
        CR[Catalogue crawler]
    end

    subgraph Data
        PG[(PostgreSQL)]
        OBJ[(MinIO / S3<br/>object storage)]
        FX[(FAISS index)]
    end

    subgraph ML Research
        TR[Offline training pipeline]
        MLF[MLflow + DVC]
        ART[Approved model artefacts]
    end

    Retail[(Retailer sites / feeds)]
    Pin[(Pinterest)]

    User --> FE --> API
    API --> M1 & M2 & M3 & M4 & M5
    API --> PG
    API --> OBJ
    API -- enqueue --> Q --> W
    W --> PG
    W --> OBJ
    W --> FX
    W -- loads --> ART
    CR --> Retail
    CR -- enqueue --> Q
    API -- board import --> Pin
    M5 -- feedback --> PG
    PG -- training datasets --> TR
    TR --> MLF --> ART
```

### 3.2 Online inference pipeline

Runs on every recommendation request, using only *approved, versioned* artefacts.

```mermaid
flowchart LR
    A[User photos] --> E1[Shared fashion encoder]
    B[Pinterest board] --> E1
    E1 --> P[Personal preference model]
    E1 --> S[Aesthetic model]
    P --> F[Preference fusion]
    S --> F
    F --> R[ANN retrieval<br/>FAISS top-K]
    R --> K[Learned ranker]
    K --> O[Ranked recommendations]
```

User profile vectors are cached; they're recomputed only when the user's inputs or the model version change.

### 3.3 Offline training pipeline

```mermaid
flowchart LR
    D[Research datasets<br/>+ exported feedback] --> PP[Preprocess / annotate]
    PP --> T[Train / fine-tune]
    T --> EV[Evaluate vs current model]
    EV --> REG{Approved?}
    REG -- yes --> PR[Register model version]
    PR --> IDX[Rebuild product embeddings + index]
    IDX --> DEP[Promote to inference]
    REG -- no --> D
```

A model is never used live until it has been evaluated, compared and explicitly promoted. User feedback becomes **training data**; it does not retrain the model on every click.

### 3.4 Async job lifecycle

```
POST /users/{id}/images   → { "job_id": "JOB123", "status": "queued" }
GET  /jobs/JOB123         → QUEUED → PROCESSING → COMPLETED | FAILED
```

---

## 4. Model architecture (Level 3)

| Component | Role | Starting point |
| --- | --- | --- |
| Shared fashion encoder | Image → embedding | Pretrained CLIP / ViT, then fashion fine-tuning |
| Personal preference model | Aggregates the user's photos (and feedback) into a "suits me" vector | Attention pooling over photo embeddings |
| Aesthetic model | Summarises a board into a style representation | Multi-prototype clustering + attention pooling |
| Preference fusion | Combines personal and aesthetic vectors | Learned gated / cross-attention fusion |
| Retriever | Fast candidate generation | FAISS (cosine / inner product) |
| Ranker | Fine-grained re-ranking | Learned model trained on feedback pairs (pairwise / listwise loss) |

Metrics: Recall@K and nDCG@K for retrieval and ranking, plus aesthetic-match and personal-fit ablations and user-study ratings.

> Model choices are **hypotheses to be tested by ablation**, not commitments. Each can be swapped behind its interface.

---

## 5. Architecture decisions

Each decision follows the ADR pattern: context → alternatives → decision → consequences. Full records should live in `docs/adr/`. This is the summary.

### ADR-001: Responsive web app (not mobile or desktop)
- **Context:** Research participants must upload images, view recommendations and give feedback; recruitment friction matters.
- **Alternatives:** native mobile, desktop.
- **Decision:** Responsive React web app.
- **Consequences:** One codebase, no app-store friction, easy participant onboarding. Less native camera integration.

### ADR-002: Modular monolith + separate worker (not microservices)
- **Context:** One developer/small team, fast ML experimentation, no independent service teams.
- **Alternatives:** microservices; single process.
- **Decision:** One backend application with strict internal module boundaries, plus one background worker.
- **Consequences:** Simple deployment and debugging; module boundaries keep later extraction possible. Scaling is coarser-grained.
- **Revisit when:** a component needs independent scaling or a different runtime/team.

### ADR-003: FastAPI backend
- **Context:** Python ML stack, async I/O, typed request/response contracts, auto-generated API docs.
- **Alternatives:** Django, Flask.
- **Decision:** FastAPI.
- **Consequences:** Native fit with PyTorch code and Pydantic validation. We assemble auth/admin/migrations ourselves (Django ships them).

### ADR-004: PostgreSQL for application data
- **Context:** Relational data: users, images, products, feedback, jobs, model versions, with traceability requirements.
- **Alternatives:** MongoDB, SQLite.
- **Decision:** PostgreSQL.
- **Consequences:** Integrity, transactions, rich queries. Requires migrations (Alembic).

### ADR-005: Object storage for images and artefacts
- **Context:** Large binary assets with different access patterns from relational rows.
- **Alternatives:** images in PostgreSQL; local filesystem.
- **Decision:** MinIO (S3-compatible), private buckets, signed time-limited URLs.
- **Consequences:** Clean separation, S3-portable. One more service to run.

### ADR-006: Asynchronous processing
- **Context:** Embedding 20+ images takes longer than an acceptable request time; crawling is slow and failure-prone.
- **Alternatives:** synchronous in-request processing.
- **Decision:** API enqueues jobs; Celery workers on Redis process them; clients poll job status.
- **Consequences:** Responsive API, retries, failure isolation. Requires job-state modelling. Kafka/RabbitMQ deliberately avoided at this scale.

### ADR-007: Separate offline training from online inference
- **Context:** Different workloads, resources and release cycles; reproducibility is a research requirement.
- **Decision:** Training produces versioned, evaluated artefacts (MLflow + DVC). Inference loads only approved versions.
- **Consequences:** No half-trained models in production; experiments are comparable and reproducible. Adds a promotion step.

### ADR-008: FAISS embedded in the worker/backend for vector search
- **Context:** Catalogue size is modest for a research prototype.
- **Alternatives:** Qdrant, pgvector, Milvus.
- **Decision:** In-process FAISS index, rebuilt per model version.
- **Consequences:** Fastest and simplest to start. Not shared across instances.
- **Revisit when:** multiple concurrent app instances, filtered search, or live index updates are needed (evaluate Qdrant).

### ADR-009: Privacy-first authentication and data handling
- **Context:** Participants upload personal photographs.
- **Decision:** Authenticated access with per-user isolation; research IDs (e.g. `P001`) separated from account identity; explicit consent for training use; deletion and withdrawal supported; encryption in transit and at rest.
- **Consequences:** More upfront design; makes research data safe to share and use.

### ADR-010: Docker Compose deployment
- **Context:** Local-first development, small user base.
- **Alternatives:** Kubernetes, serverless.
- **Decision:** Docker Compose for every service. GPU training runs locally or on rented cloud GPU.
- **Consequences:** One-command setup. No orchestration overhead.

### ADR-011: Catalogue sourced via crawler/feeds behind an ingestion interface
- **Context:** "Scour the net" is legally and technically messy.
- **Decision:** A crawler module that writes normalised products (image, title, price, URL, source) to the catalogue; prefer official feeds/APIs where available and respect robots.txt and terms of service. Products are embedded and indexed like any other image.
- **Consequences:** Retailer sources are pluggable; compliance is explicit rather than incidental.

---

## 6. Failure behaviour

| Failure | Behaviour |
| --- | --- |
| Upload interrupted | Client retries; partial uploads are discarded |
| Image can't be decoded | Marked invalid; reported to user |
| Inference fails | Job retried, then `FAILED` with reason |
| Worker crashes | Recoverable jobs requeued |
| FAISS index unavailable | Controlled error; never fabricate results |
| Model version unavailable | Fall back to last approved compatible version |
| Product image missing | Fallback image or omit product |

## 7. Observability

Structured logs; job duration and failure counts; inference and recommendation latency; **model version attached to every recommendation**; retrieval and ranking metrics. Prometheus/Grafana later if needed.

---

## 8. Technology summary

| Layer | Choice |
| --- | --- |
| Frontend | React |
| Backend | Python, FastAPI (modular monolith) |
| Background jobs | Celery + Redis |
| Relational DB | PostgreSQL |
| Object storage | MinIO (S3-compatible) |
| Vector search | FAISS |
| ML | PyTorch, CLIP/ViT encoders |
| Experiment tracking | MLflow |
| Data/pipeline versioning | DVC |
| Deployment | Docker Compose |

## 9. Planned repository layout

```
FashionMania/
├── README.md
├── docs/
│   ├── srs.md              # requirements
│   ├── adr/                # one file per decision
│   └── diagrams/
├── frontend/               # React app
├── backend/                # FastAPI modular monolith
│   └── app/{users,catalogue,jobs,recommendations,feedback}/
├── worker/                 # Celery tasks, crawler
├── ml/                     # models, training, evaluation, inference
├── infra/                  # docker-compose, env templates
└── data/                   # DVC-tracked, git-ignored
```

## 10. Roadmap

1. **Architecture first:** SRS, context/container/data-flow diagrams, ADRs, DB schema, ML pipeline design.
2. **Vertical slice:** upload photos → embed → retrieve from a small catalogue → show results.
3. Add the Pinterest aesthetic model and fusion.
4. Add feedback capture and the learned ranker.
5. Build the evaluation harness and ablations.
6. Scale the crawler and catalogue.

## 11. Guiding principle

> Architecture is not about picking the most sophisticated technology. It is about making deliberate decisions that satisfy the requirements while controlling complexity. Start with logical modularity, not distributed deployment, and be able to defend every choice.
