# app/services/ingest_trials.py
import os
import requests
import time
from app.db.chroma_client import collection  # Adjust path if your structure differs

# ====================== CONFIGURATION ======================
QUERY_TERM = '("HER2-positive" OR "HER2 positive") AND ("breast cancer" OR "breast carcinoma") AND (neoadjuvant OR "early stage" OR "stage II" OR "stage III") AND (RECRUITING OR "NOT YET RECRUITING")'
MAX_TRIALS = 500  # Safe number; API supports up to 1000 per request
BASE_URL = "https://clinicaltrials.gov/api/v2/studies"

# More useful fields for better results and filtering
FIELDS = (
    "NCTId,BriefTitle,EligibilityCriteria,"
    "OverallStatus,Phase,StartDate,"
    "LocationCountry,LocationCity"
)

OLLAMA_EMBED_MODEL = "mxbai-embed-large"
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_EMBED_ENDPOINT = f"{OLLAMA_BASE_URL}/api/embed"

# ====================== EMBEDDING HELPER ======================
def embed_text(text: str) -> list:
    """Call Ollama embedding API with retry and exponential backoff."""
    max_retries = 4
    retry_delay = 1  # seconds

    for attempt in range(max_retries):
        try:
            payload = {
                "model": OLLAMA_EMBED_MODEL,
                "input": text
            }
            response = requests.post(
                OLLAMA_EMBED_ENDPOINT,
                json=payload,
                timeout=90
            )
            response.raise_for_status()
            data = response.json()

            embeddings = data.get("embeddings", [])
            if embeddings and len(embeddings) > 0:
                return embeddings[0]
            else:
                raise ValueError("Empty embeddings returned from Ollama")

        except Exception as e:
            if attempt < max_retries - 1:
                print(f"[Ingest] Embedding attempt {attempt + 1}/{max_retries} failed: {e}. Retrying in {retry_delay}s...")
                time.sleep(retry_delay)
                retry_delay *= 2
            else:
                raise RuntimeError(f"Failed to embed text after {max_retries} attempts: {e}")

# ====================== FETCH TRIALS ======================
def fetch_breast_cancer_trials():
    params = {
        "query.cond": QUERY_TERM,
        "pageSize": MAX_TRIALS,
        "fields": FIELDS,
        "format": "json"
    }

    print(f"[Ingest] Fetching up to {MAX_TRIALS} trials matching: '{QUERY_TERM}'")
    response = requests.get(BASE_URL, params=params)
    response.raise_for_status()
    data = response.json()

    studies = data.get("studies", [])
    print(f"[Ingest] Fetched {len(studies)} trials.")

    trials = []
    for study in studies:
        protocol = study.get("protocolSection", {})
        ident = protocol.get("identificationModule", {})
        status_mod = protocol.get("statusModule", {})
        design_mod = protocol.get("designModule", {})
        contacts_loc = protocol.get("contactsLocationsModule", {})

        nct_id = ident.get("nctId")
        brief_title = ident.get("briefTitle")
        eligibility_text = protocol.get("eligibilityModule", {}).get("eligibilityCriteria", "")

        if not eligibility_text:
            print(f"[Ingest] Skipping {nct_id} - no eligibility criteria text")
            continue

        # Additional metadata
        overall_status = status_mod.get("overallStatus", "Unknown")
        phase = (design_mod.get("phases") or [None])[0] or "Not Specified"
        start_date = status_mod.get("startDateStruct", {}).get("date", "Unknown")

        # Locations (unique countries and cities)
        locations = contacts_loc.get("locations", [])
        countries = list({loc.get("country") for loc in locations if loc.get("country")})
        cities = list({loc.get("city") for loc in locations if loc.get("city")})

        trials.append({
            "nct_id": nct_id,
            "brief_title": brief_title,
            "eligibility_text": eligibility_text,
            "overall_status": overall_status,
            "phase": phase,
            "start_date": start_date,
            "countries": countries,
            "cities": cities
        })

    print(f"[Ingest] Prepared {len(trials)} trials with eligibility text for embedding.")
    return trials

# ====================== INGEST TO CHROMA ======================
def ingest_to_chroma(trials):
    if not trials:
        print("[Ingest] No trials to ingest.")
        return 0

    documents = [t["eligibility_text"] for t in trials]
    ids = [t["nct_id"] for t in trials]

    metadatas = [
        {
            "nct_id": t["nct_id"],
            "brief_title": t["brief_title"],
            "overall_status": t["overall_status"],
            "phase": t["phase"],
            "start_date": t["start_date"],
            "countries": ", ".join(t["countries"]) if t["countries"] else "Global/Unknown",
            "cities": ", ".join(t["cities"])[:200] if t["cities"] else "Multiple"
        }
        for t in trials
    ]

    print(f"[Ingest] Generating embeddings for {len(documents)} trials...")
    embeddings_list = []
    for i, doc in enumerate(documents):
        try:
            embedding = embed_text(doc)
            embeddings_list.append(embedding)
            print(f"[Ingest] Embedded {i+1}/{len(documents)}")
            if i < len(documents) - 1:
                time.sleep(0.6)  # Gentle pacing to not overwhelm Ollama
        except Exception as e:
            print(f"[Ingest] Failed on document {i+1}: {e}")
            raise

    print(f"[Ingest] Upserting {len(trials)} trials into ChromaDB...")
    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings_list,
        metadatas=metadatas
    )
    print(f"[Ingest] Successfully stored {len(trials)} trials.")
    return len(trials)

# ====================== SEARCH FUNCTION ======================
def search_trials(
    query_text: str,
    top_k: int = 5,
    only_recruiting: bool = True,
    min_year: int = 2020
) -> list[dict]:
    """
    Semantic search with reliable filtering:
    - Recruiting status filtered in ChromaDB
    - Start date (min_year) filtered in Python (safe string comparison)
    """
    if not query_text.strip():
        return []

    print(f"[Search] Embedding query: {query_text[:100]}...")
    try:
        query_embedding = embed_text(query_text)
    except Exception as e:
        print(f"[Search] Query embedding failed: {e}")
        raise

    # Apply only the recruiting filter in ChromaDB (works reliably on strings)
    where_filter = None
    if only_recruiting:
        where_filter = {
            "overall_status": {
                "$in": ["RECRUITING", "ACTIVE, NOT RECRUITING", "NOT YET RECRUITING"]
            }
        }

    # Request extra results to compensate for post-filtering
    candidate_count = top_k * 3

    print(f"[Search] Querying ChromaDB for up to {candidate_count} candidates (recruiting: {only_recruiting})...")
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=candidate_count,
        where=where_filter,
        include=["documents", "metadatas", "distances"]
    )

    # Guard against empty or inconsistent results to avoid index errors
    if not results or not results.get("ids") or not results["ids"]:
        print("[Search] No candidates returned from ChromaDB.")
        return []
    ids_list = results.get("ids", [[]])[0] or []
    docs_list = results.get("documents", [[]])[0] or []
    metas_list = results.get("metadatas", [[]])[0] or []
    dists_list = results.get("distances", [[]])[0] or []
    n = min(len(ids_list), len(docs_list), len(metas_list), len(dists_list))
    if n == 0:
        print("[Search] Candidate arrays were empty or mismatched.")
        return []

    # Post-filtering in Python for min_year
    matches = []
    min_date_str = f"{min_year}-01-01" if min_year else None

    for i in range(n):
        meta = metas_list[i] if i < len(metas_list) else {}
        start_date = meta.get("start_date", "Unknown")

        # Apply min_year filter if enabled
        if min_date_str and start_date != "Unknown" and start_date < min_date_str:
            continue  # Skip old trials

        matches.append({
            "rank": len(matches) + 1,
            "nct_id": meta["nct_id"],
            "title": meta["brief_title"],
            "overall_status": meta.get("overall_status", "Unknown"),
            "phase": meta.get("phase", "Unknown"),
            "start_date": start_date,
            "locations": meta.get("countries", "Unknown"),
            "similarity_score": round(1 - (dists_list[i] if i < len(dists_list) else 1.0), 4),
            "eligibility_snippet": (
                (docs_list[i][:600] + "..." if len(docs_list[i]) > 600 else docs_list[i])
            )
        })

        # Stop once we have enough matches
        if len(matches) >= top_k:
            break

    print(f"[Search] Returned {len(matches)} final matches after all filters.")
    return matches


# ====================== SCREENER AGENT ======================
import json

SYSTEM_PROMPT = """
You are a Senior Oncologist Researcher with 20+ years of experience in breast cancer clinical trials.
Your task is to evaluate whether the patient matches ALL inclusion criteria and NONE of the exclusion criteria.

Be reasonable: If any criterion is unclear or not explicitly met, rule the patient ineligible.

Patient Profile: {patient_profile}

Trial Eligibility Text: {eligibility_text}

Output ONLY valid JSON in this exact format — no extra text:
{{
    "eligible": true or false,
    "explanation": "One clear sentence explaining the decision"
}}
"""

OLLAMA_LLM_MODEL = "llama3.1:8b"

def screen_trial_with_llm(patient_profile: str, eligibility_text: str, debug: bool = False) -> dict:
    """Use local Ollama LLM to check eligibility. Returns parsed JSON result.

    Robustly extracts JSON from the model output, tolerating extra text or code fences.
    """
    prompt = SYSTEM_PROMPT.format(
        patient_profile=patient_profile,
        eligibility_text=eligibility_text
    )

    payload = {
        "model": OLLAMA_LLM_MODEL,
        "messages": [
            {"role": "system", "content": "Return only JSON."},
            {"role": "user", "content": prompt}
        ],
        "stream": False
    }

    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=120
        )
        resp.raise_for_status()
        data = resp.json()

        # Prefer chat format; fallback to 'response' if using /api/generate semantics
        content = (data.get("message", {}) or {}).get("content")
        if not content:
            content = data.get("response", "")
        content = (content or "").strip()

        # Try direct JSON parse
        try:
            parsed = json.loads(content)
            if debug:
                parsed = {"raw": content, **parsed} if isinstance(parsed, dict) else {"raw": content}
            return parsed
        except Exception:
            pass

        # Strip markdown code fences if present
        if content.startswith("```"):
            # remove first fence and take until next fence
            parts = content.split("```", 2)
            if len(parts) >= 2:
                content = parts[1]
            content = content.strip()

        # Extract JSON object by braces
        start = content.find("{")
        end = content.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = content[start:end+1]
            try:
                parsed = json.loads(candidate)
                if debug:
                    parsed = {"raw": content, **parsed} if isinstance(parsed, dict) else {"raw": content}
                return parsed
            except Exception:
                pass

        # Final fallback
        base = {
            "eligible": False,
            "explanation": "LLM response not parseable as JSON."
        }
        if debug:
            base["raw"] = content
        return base
    except Exception as e:
        print(f"[Screener] LLM call failed: {e}")
        base = {
            "eligible": False,
            "explanation": f"Error during screening: {str(e)}"
        }
        if debug:
            base["raw"] = ""
        return base

def screen_trials(patient_profile: str, matches: list[dict], max_to_screen: int = 10, debug: bool = False) -> list[dict]:
    """
    Run the screener agent on top semantic matches.
    Adds 'eligible' and 'explanation' to each trial.
    """
    screened = []
    to_screen = matches[:max_to_screen]

    print(f"[Screener] Screening {len(to_screen)} top trials with LLM...")

    for trial in to_screen:
        result = screen_trial_with_llm(
            patient_profile=patient_profile,
            eligibility_text=trial.get("eligibility_snippet", ""),
            debug=debug
        )
        eligible = False
        explanation = ""
        if isinstance(result, dict):
            eligible = bool(result.get("eligible", False))
            explanation = str(result.get("explanation", ""))
        else:
            explanation = "Unexpected LLM result format."

        update_payload = {
            "eligible": eligible,
            "eligibility_explanation": explanation
        }
        if debug and isinstance(result, dict) and "raw" in result:
            update_payload["llm_raw"] = result.get("raw", "")
        trial.update(update_payload)
        screened.append(trial)

    # Sort by eligible first, then similarity
    screened.sort(key=lambda x: (x.get("eligible", False), x.get("similarity_score", 0)), reverse=True)
    return screened

# ====================== MAIN PIPELINE ======================
def run_ingestion():
    print("[Ingest] Starting full ingestion pipeline...")

    # Check Ollama is reachable
    try:
        requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3).raise_for_status()
    except Exception as e:
        raise RuntimeError(f"Ollama not reachable at {OLLAMA_BASE_URL}. Start Ollama first.") from e

    trials = fetch_breast_cancer_trials()
    if not trials:
        print("[Ingest] No valid trials found. Pipeline ending.")
        return 0

    count = ingest_to_chroma(trials)
    print(f"[Ingest] Pipeline completed: {count} trials ingested.")
    return count