# main.py
from fastapi import FastAPI, BackgroundTasks, HTTPException
from pydantic import BaseModel
from app.services.ingest_trials import run_ingestion, search_trials, screen_trials

app = FastAPI()

@app.get("/")
async def root():
    return {"message": "Hello, World!"}

@app.get("/fetch-clinical-trials")
async def fetch_clinical_trials(background_tasks: BackgroundTasks):
    """
    Trigger the ingestion of modern HER2-related breast cancer trials into ChromaDB.
    """
    def ingestion_task():
        try:
            count = run_ingestion()
            print(f"[API] Ingestion completed: {count} trials stored.")
        except Exception as e:
            print(f"[API] Ingestion failed: {str(e)}")

    background_tasks.add_task(ingestion_task)
    
    return {
        "message": "Clinical trials ingestion started in background.",
        "details": "Fetching up to 500 active/recruiting HER2-related breast cancer trials.",
        "tip": "This may take 10-30 minutes. Check server logs for progress."
    }

# === Patient Criteria Search Model ===
class PatientCriteria(BaseModel):
    criteria: str                    # Required: natural language patient description
    top_k: int = 5                   # Optional: how many results to return
    only_recruiting: bool = True     # Optional: filter for active/recruiting trials
    min_year: int = 2020             # Optional: only trials started from this year onward
    debug: bool = False              # Optional: include raw LLM output for diagnostics

@app.post("/patient-criteria-information")
async def patient_criteria_information(patient: PatientCriteria):
    """
    Full local AI pipeline:
    1. Semantic search using ChromaDB + Ollama embeddings
    2. Local Ollama 8B model acts as Senior Oncologist to screen eligibility
    3. Returns accurately assessed, recruiting trials with explanations
    """
    if not patient.criteria.strip():
        raise HTTPException(status_code=400, detail="Please provide patient criteria.")

    try:
        # Step 1: Semantic search — get more candidates than needed for better screening
        semantic_matches = search_trials(
            query_text=patient.criteria,
            top_k=patient.top_k * 2,           # Retrieve extra (e.g., 20 if top_k=10)
            only_recruiting=patient.only_recruiting,
            min_year=patient.min_year
        )

        if not semantic_matches:
            return {
                "message": "No trials found matching your profile with the current filters.",
                "query": patient.criteria,
                "applied_filters": {
                    "only_recruiting": patient.only_recruiting,
                    "min_year": patient.min_year
                },
                "matches": []
            }

        # Step 2: Run the local Ollama "Senior Oncologist" screener agent
        print(f"[API] Screening {len(semantic_matches)} semantic candidates with Ollama agent...")
        screened_matches = screen_trials(
            patient_profile=patient.criteria,
            matches=semantic_matches,
            max_to_screen=patient.top_k * 2,
            debug=patient.debug
        )

        # Step 3: Final output — limit to requested top_k, sorted by eligibility first
        final_matches = screened_matches[:patient.top_k]

        eligible_count = sum(1 for trial in final_matches if trial.get("eligible", False))

        return {
            "message": (
                f"Local AI oncologist reviewed {len(semantic_matches)} candidates → "
                f"{eligible_count} patient appears truly eligible "
                f"(out of {len(final_matches)} shown below)"
            ),
            "query": patient.criteria,
            "applied_filters": {
                "only_recruiting": patient.only_recruiting,
                "min_year": patient.min_year
            },
            "total_candidates_screened": len(semantic_matches),
            "matches": final_matches
        }

    except Exception as e:
        # Emit debug-friendly response instead of a 500 when requested
        import traceback
        err_msg = str(e)
        err_trace = traceback.format_exc()
        print(f"[API] Patient criteria processing failed: {err_msg}\n{err_trace}")
        if getattr(patient, "debug", False):
            return {
                "message": "Matching or eligibility screening encountered an error.",
                "error": err_msg,
                "trace": err_trace,
                "tip": "Check that Ollama is running and your LLM is pulled."
            }
        raise HTTPException(
            status_code=500,
            detail="Internal error during matching or eligibility screening. "
                   "Ensure Ollama is running and your 8B model is loaded."
        )