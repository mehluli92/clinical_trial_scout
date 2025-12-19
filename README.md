# HER2+ Breast Cancer Trial Matcher (Local)

A fully local clinical trial scout focused on HER2-positive breast cancer. It uses:
- Local ChromaDB for semantic search over trial eligibility texts
- Local Ollama LLM acting as a "Senior Oncologist" to screen eligibility
- Optional FastAPI backend to trigger ingestion and expose the pipeline
- A Streamlit UI for interactive matching

No external APIs are called at runtime by the UI; Ollama and Chroma run locally. Trial data originates from ClinicalTrials.gov during ingestion.

## Prerequisites
- macOS/Linux with Python 3.10+
- [Ollama](https://ollama.com/) running locally (default: http://localhost:11434)
- Models:
  - `mxbai-embed-large` (embeddings)
  - `llama3.1:8b` (oncologist screener)
- ChromaDB will persist data in `chroma_db/` (ignored by git)

Pull required Ollama models:

```bash
ollama pull mxbai-embed-large
ollama pull llama3.1:8b
```

## Setup
Create a virtual environment and install requirements:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Ingest Trials (one-time or refresh)
You can ingest HER2-positive breast cancer trials into Chroma via either path:

- Using the FastAPI endpoint (runs ingestion in the background):
  1) Start the API server
  ```bash
  uvicorn main:app --reload --port 8000
  ```
  2) Trigger ingestion in another terminal
  ```bash
  curl http://127.0.0.1:8000/fetch-clinical-trials
  ```

- Or run ingestion directly from Python REPL:
  ```bash
  python -c "from app.services.ingest_trials import run_ingestion; run_ingestion()"
  ```

This step fetches up to 500 trials and stores embeddings + metadata into Chroma.

## Run the Apps
- FastAPI backend (optional but useful for ingestion and API access):
```bash
uvicorn main:app --reload --port 8000
```

- Streamlit UI (primary user interface):
```bash
streamlit run streamlit_app.py
```

## Health Check
Verify local components before searching:

- Ollama is reachable and models available:
```bash
curl http://localhost:11434/api/tags
```

- Test embeddings model responds:
```bash
curl -s http://localhost:11434/api/embed \
  -H "Content-Type: application/json" \
  -d '{ "model": "mxbai-embed-large", "input": "test text" }'
```

- Test chat LLM responds (JSON-only prompt):
```bash
curl -s http://localhost:11434/api/chat \
  -H "Content-Type: application/json" \
  -d '{ "model": "llama3.1:8b", "messages": [{"role":"system","content":"Return only JSON."},{"role":"user","content":"{\\"ping\\": true}"}], "stream": false }'
```

- Check Chroma collection and item count:
```bash
python -c "from app.db.chroma_client import collection; print({'collection': collection.name, 'count': collection.count()})"
```

- If count is 0, (re)ingest trials:
```bash
python -c "from app.services.ingest_trials import run_ingestion; run_ingestion()"
```

## Usage
1. Ensure Ollama is running and models are pulled.
2. Ingest trials if not already done.
3. Open the Streamlit app.
4. Enter a patient profile in the sidebar, set filters, and click "Find Matching Trials".
5. Review ranked trials. Each shows eligibility (✅/❌), phase, status, start date, locations, similarity score, and a link to ClinicalTrials.gov.

## Project Structure
- [main.py](main.py): FastAPI server with ingestion + matching endpoints
- [app/services/ingest_trials.py](app/services/ingest_trials.py): Fetch, embed, store, search, and screen functions
- [app/db/chroma_client.py](app/db/chroma_client.py): Chroma persistent client/collection
- [streamlit_app.py](streamlit_app.py): Streamlit UI (local, no external APIs)
- [requirements.txt](requirements.txt): Dependencies
- [chroma_db/](chroma_db): Local vector store (ignored by git)

## Notes
- Local-only by default; data source is ClinicalTrials.gov.
- Results are experimental. Always verify eligibility with a qualified oncologist.
