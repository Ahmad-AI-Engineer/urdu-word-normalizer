# Urdu Word Normalizer

An Urdu stemming interface and evaluation toolkit with structured model responses, token-level processing and archived benchmark artifacts.

## Architecture

```mermaid
flowchart LR
  N0["Browser interface"]
  N1["FastAPI"]
  N2["Stemming service"]
  N3["OpenRouter model"]
  N0 --> N1 --> N2 --> N3
```

## Workflow

```mermaid
flowchart TD
  N0["Enter Urdu text"]
  N1["Tokenize and deduplicate"]
  N2["Retrieve cached or generated stems"]
  N3["Reconstruct response"]
  N4["Display results"]
  N0 --> N1 --> N2 --> N3 --> N4
```

## Setup and dependencies

Python, the listed requirements and OpenRouter credentials. Archived metrics describe the previous model, not the current model.

The implementation and operational notes below retain the detailed setup instructions.

Environment files, access tokens and runtime exports are intentionally excluded. Create local configuration with your own accounts; never commit it.

## Validation status

This repository publishes source code and documentation, not a hosted application. External API calls, account-specific integrations and production deployment require separate validation. No new accuracy, uptime or business-impact claims are made by this publication.

## Implementation guide


An demonstration and evaluation system for AI-powered Urdu morphological stemming. Powered by OpenRouter (`openai/gpt-4.1-mini`), deterministic greedy inference, and served through a modern dark-themed FastAPI web application featuring classic Urdu typography (*Noto Nastaliq Urdu*).

---

## 1. Verified Model Performance & Benchmark Metrics

The metrics below describe the archived benchmark in `results/deterministic_v1/`, collected before the OpenRouter migration. They do not measure the current GPT-4.1 mini model. The curated dataset contains 265 samples (`data/test.csv`: 260 words + 5 sentences), evaluated with `temperature=0.0` and prompt version `urdu-stem-v5-deterministic`. Run a new evaluation to measure the current model.

### Word-Level Benchmark Metrics (260 Words)

| Metric | Score | Details |
|---|---|---|
| **Exact Match Accuracy** | **86.5%** | 225 out of 260 words exact match |
| **Changed-Word Accuracy** | **82.5%** | 165 out of 200 inflected words stemmed accurately (Target: $\ge 80\%$) |
| **Unchanged-Word Accuracy** | **100.0%** | 60 out of 60 base forms correctly preserved without over-stemming |
| **Character-Level Accuracy**| **94.8%** | High orthographic proximity |
| **Average Edit Distance** | **0.2077** | Minimal character-level deviations |

### Error Breakdown (35 Total Word Errors)

| Error Type | Count | Description / Pattern |
|---|---|---|
| **Under-stemming** | 29 | Suffix partially retained (e.g. `وفائیں` $\rightarrow$ `وفاء` instead of `وفا`) |
| **Substitution** | 3 | Orthographic variance on rare vowel endings |
| **Unrelated** | 2 | Distinct dictionary shift |
| **Over-stemming** | 1 | Stripped valid root character |

### Sentence-Level Benchmark Metrics (5 Sentences)

| Metric | Score | Details |
|---|---|---|
| **Sentence Exact Match** | **40.0%** | 2 out of 5 sentences exact string match |
| **Urdu Word Tokens** | **25 tokens** | Total Urdu words within sentence tests |
| **Token Accuracy** | **84.0%** | 21 out of 25 sentence tokens correctly stemmed |
| **Changed-Token Accuracy** | **73.3%** | 11 out of 15 inflected sentence tokens accurately stemmed |
| **Unchanged-Token Accuracy** | **100.0%** | 10 out of 10 base tokens perfectly preserved |

> **Primary Goal Verification:** PASS — Changed-word accuracy reaches **82.5%** (exceeding the $\ge 80\%$ benchmark target) while maintaining **100% precision** on unchanged words.

---

## 2. Architecture & Clean Directory Structure

All paths in the project are dynamically resolved relative to the project root, allowing scripts and servers to be executed from any current working directory without path collisions or stray directories.

```text
urdu_stemmer/
├── app/
│   ├── main.py                  # FastAPI application entry point, lifespan banner, static mount
│   ├── routes.py                # Endpoints: GET /, POST /api/stem, GET /api/health
│   ├── config.py                # Centralized APP_VERSION, env configuration, dynamic paths
│   ├── services/
│   │   └── stemmer_service.py   # Sentence tokenizer, dedup, sentence reconstructor, run logger
│   ├── templates/
│   │   └── index.html           # Minimalist dark-theme Jinja2 template with Noto Nastaliq Urdu
│   └── static/
│       ├── css/style.css        # Charcoal, muted gold & emerald theme, responsive layout
│       └── js/app.js            # Client word counter, API connector, word-by-word diff table
├── src/                         # Core NLP & Inference Layer
│   ├── openrouter_api.py        # OpenRouterStemmerClient (structured JSON, dynamic cache)
│   ├── prompt.py                # Fixed Morphological Stemming system prompt (v5-deterministic)
│   ├── evaluate.py              # Benchmark evaluator engine (dynamic dataset & results paths)
│   └── metrics.py               # Edit distance & classification metrics
├── cache/                       # Persistent JSON prediction cache (SHA-256 keyed)
│   └── predictions_*.json
├── data/
│   └── test.csv                 # 265-sample benchmark dataset (260 words + 5 sentences)
├── results/                     # Evaluation results and archived runs
│   ├── deterministic_v1/        # Archived pre-migration benchmark outputs
│   │   ├── evaluation_report.txt
│   │   ├── run_metadata.json
│   │   ├── word_predictions.csv
│   │   ├── word_errors.csv
│   │   ├── sentence_predictions.csv
│   │   └── sentence_errors.csv
│   └── previous/                # Archived previous run outputs
├── test.py                      # Unified evaluation verification script
├── Dockerfile                   # Production container definition (Python 3.12-slim, non-root)
├── docker-compose.yml           # App service and named volume persistence
├── .dockerignore                # Container context ignore rules
├── .env.example                 # Sanitized environment template with documented options
├── .gitignore                   # Production-ready git ignore rules
├── requirements.txt             # Minimal dependencies (FastAPI, Uvicorn, Jinja2, OpenAI, etc.)
└── README.md
```

---

## 3. Quick Start & Setup

### Prerequisites
- Python 3.10+
- OpenRouter account with an API key and available credits

### 1. Setup Virtual Environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure Environment

Create a local `.env` using the configuration values below:

```powershell
# Create .env locally using the configuration documented below
```

Edit `.env` to provide your OpenRouter API key:

```ini
OPENROUTER_API_KEY=your_openrouter_key
OPENROUTER_MODEL=openai/gpt-4.1-mini
# This model uses paid OpenRouter credits.

BATCH_SIZE=20
REQUEST_DELAY_SECONDS=2.0
MAX_API_CALLS_PER_RUN=20
MAX_RETRIES=5

APP_VERSION=1.0.0
MAX_DEMO_WORDS=20

# Optional server configuration
HOST=127.0.0.1
PORT=8000
```

---

## 4. Benchmark Verification (`test.py`)

Run the deterministic benchmark verification script across all 260 words and 5 sentences:

```powershell
# Run using default dataset (data/test.csv) and output directory (results/)
python test.py

# Or specify custom paths if needed:
python test.py --dataset data/test.csv --output-dir results
```

> **Dynamic Path Resolution:** You can run `test.py` directly from `urdu_stemmer/` or from any parent directory (e.g. `python urdu_stemmer/test.py`). All paths are dynamically anchored to the project root.

### Evaluation Outputs
Results are generated in `results/deterministic_v1/`:
- `evaluation_report.txt` — Formatted metrics, category breakdowns, and comparisons.
- `word_predictions.csv` — Full word predictions with gold stems and edit distances.
- `word_errors.csv` — Subset of erroneous word predictions classified by error type.
- `sentence_predictions.csv` — Reconstructed sentences, exact match flags, token counts.
- `sentence_errors.csv` — Non-matching sentence records.
- `run_metadata.json` — Model parameters, timestamp, cache hit counts, API call tally.

Previous run outputs in `results/` are safely archived to `results/previous/`.

---

## 5. Running the Web Application

Start the FastAPI application using Uvicorn:

```powershell
uvicorn app.main:app --reload
```

Or run the entrypoint script directly:

```powershell
python app/main.py
```

Console startup banner:
```text
==================================================
  Urdu Stemmer Demo  v1.0.0
  Model : openai/gpt-4.1-mini
  URL   : http://127.0.0.1:8000
==================================================
```

Open your browser at **[http://127.0.0.1:8000](http://127.0.0.1:8000)**. Interactive API documentation is available at **`/docs`**.

---

## 6. Docker Deployment

The production image runs as a non-root user. Docker Compose stores the cache and demo run logs in named volumes. The image does not contain `.env`, local cache files, or benchmark output.

### Option A: Using Docker Compose (Recommended)

Create a local `.env` using the configuration values below, set a valid `OPENROUTER_API_KEY`, then start the container:

```powershell
docker compose up --build
```

Open `http://localhost:8000`. Set `HOST_PORT` in `.env` if port 8000 is already in use. Check `http://localhost:8000/api/health` for `"status":"ok"`; Docker marks the container unhealthy when the API key is missing. The health endpoint checks configuration, not connectivity or credits on OpenRouter.

To run in detached background mode:
```powershell
docker compose up -d --build
```

Stop the container:
```powershell
docker compose down
```

`docker compose down` keeps the cache and logs. `docker compose down -v` deletes their volumes.

### Option B: Using Plain Docker CLI

Build the Docker image:
```powershell
docker build -t urdu-stemmer .
```

Run the container with your `.env` file and named volumes:
```powershell
docker run -d `
  --name urdu-stemmer `
  -p 8000:8000 `
  --env-file .env `
  -v urdu-stemmer-cache:/app/cache `
  -v urdu-stemmer-results:/app/results `
  urdu-stemmer
```

### Running Benchmark Evaluations in Docker

The production image omits benchmark data and scripts. Run evaluation from the project directory after installing `requirements.txt`; this uses the OpenRouter API and may incur usage:
```powershell
python test.py
```

### Publish to Git

`.env`, Python artifacts, runtime cache, and demo logs are ignored by Git. Commit the source, `.env.example`, Docker files, and benchmark data, then add your repository remote and push:

```powershell
git remote add origin <repository-url>
git push -u origin main
```

---

## 7. Web Interface Features

- **Classic Urdu Visual Identity:** Dark charcoal background, muted gold accents, deep emerald highlights, and Google Fonts *Noto Nastaliq Urdu*.
- **Interactive Workspace:**
  - Live Urdu word counter (`0 / 20 Urdu words`) with automatic button lockout if limit is exceeded.
  - Side-by-side comparison of original and stemmed text with one-click **Copy Result**.
  - **Word-by-Word Transformation Table** color-coding changed words in gold and unchanged words in emerald.
  - Performance chips reporting word count, changed count, cache hits, API calls, and latency in milliseconds.
  - 5 preloaded demo cards for single words, multi-word lists, and sentences.

---

## 8. API Protection & Cost Safeguards

1. **Strict Word Limit:** Submissions are capped at 20 Urdu words per request to keep inference within a single prompt batch.
2. **Pre-API Deduplication:** Repeated words in sentences (e.g. `کتابیں کتابیں`) are deduplicated prior to querying the API or cache, then remapped into the reconstructed sentence.
3. **Persistent JSON Cache:** Word predictions are permanently cached under `cache/` by model, prompt hash, and parameters. Repeated words incur 0 API latency and 0 API cost.
4. **Resilient Retry Logic:** Automatic exponential backoff retries only transient network errors (HTTP 429, 500, 502, 503, 504, connection drops). Hard client errors (400, 402, 403, 404) or malformed JSON fail fast to protect credits.
5. **Zero Credential Leakage:** `OPENROUTER_API_KEY` is loaded strictly on the backend and never exposed to the frontend.
