# Local RAG Pipeline (FastAPI, Inngest, Qdrant, OpenRouter)

A local Retrieval-Augmented Generation (RAG) web app for uploading PDF documents, indexing them into a vector database, and querying them with an LLM.

> Built by following Tech With Tim's RAG tutorial (https://www.youtube.com/watch?v=AUQJ9eeP-Ls&t=3190s), with custom modifications for OpenRouter free-tier stability.

## Tech Stack
- **Backend:** FastAPI + Uvicorn
- **Orchestration:** Inngest (Dev Server + `step.ai.infer`)
- **Vector Database:** Qdrant (via Docker)
- **Frontend:** Streamlit
- **LLM & Embeddings:** OpenRouter (`nvidia/nemotron-3.5-lightning:free`)
- **Package Manager:** `uv`

## Setup & Installation

### Prerequisites
- [Python 3.11+](https://www.python.org/downloads/)
- [uv](https://docs.astral.sh/uv/)
- [Docker Desktop](https://www.docker.com/products/docker-desktop/)
- [Node.js](https://nodejs.org/) (for running the Inngest Dev Server via `npx`)
- A free [OpenRouter API key](https://openrouter.ai/)

### 1. Clone the repository

### 2. Install dependencies
You do **not** need to run `uv init` or manually create a virtual environment. `uv sync` reads `pyproject.toml`, `uv.lock`, and `.python-version` to recreate `.venv` with the exact package versions:
```bash
uv sync
```

### 3. Configure environment variables
Create a `.env` file in the root directory and add your OpenRouter API key:
```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

### 4. Start Qdrant (Vector Database)
Start a local Qdrant container. Docker will automatically create a local `qdrant_storage/` folder to persist your vector data.

**Windows (PowerShell):**
```powershell
docker run -d --name qdrantRagDb -p 6333:6333 -v "$(pwd)/qdrant_storage:/qdrant/storage" qdrant/qdrant 
```

### 5. Run the application (3 terminals)

**Terminal 1 — FastAPI backend:**
```bash
uvicorn main:app --reload
```

**Terminal 2 — Inngest Dev Server:**
```bash
npx inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest --no-discovery 
```

**Terminal 3 — Streamlit frontend:**
```bash
uv run streamlit run .\streamlit_app.py
```

Once all three services are running:
- Open the **Streamlit UI** to upload a PDF and ask questions. (The `uploads/` folder is created automatically on your first upload.)
- Open the **Inngest Dev Server** to inspect runs, steps, and registered functions.

## Modifications & Debugging Notes
A few adjustments were made beyond the base tutorial to keep the app stable on OpenRouter's free tier:
- **Pinned free model:** Utilized `nvidia/nemotron-3.5-lightning:free` for consistent routing and response speed at no cost to the user.
- **Disabled reasoning tokens & expanded token budget:** Set `"reasoning": {"effort": "none"}` and `"max_tokens": 2048` in `ctx.step.ai.infer` so thinking tokens don't consume the output budget and truncate answers.
- **Inngest throttle config:** Updated `inngest.Throttle(...)` to use `limit=2` instead of `count=2`.

> **Note on free-tier limits:** OpenRouter's free tier is subject to shared rate limits (20 requests/min and 50 requests/day) and occasional upstream timeouts. If a query times out or returns a `429`, wait a moment and retry.
