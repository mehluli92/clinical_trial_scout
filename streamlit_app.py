"""
Streamlit app: HER2+ Breast Cancer Trial Matcher (fully local)
- Uses local ChromaDB + local Ollama via imported functions
- No external APIs are called directly here.

Run: streamlit run streamlit_app.py
"""

from __future__ import annotations

import typing as t

import streamlit as st

from app.services.ingest_trials import search_trials, screen_trials

# ----------------------------- Page Configuration -----------------------------
st.set_page_config(
    page_title="HER2+ Breast Cancer Trial Matcher",
    page_icon="🩺",
    layout="centered",
)

# ------------------------------- Custom Styling -------------------------------
# Light CSS to style eligibility badges and links
st.markdown(
    """
    <style>
    .eligible-badge {
        color: #0f5132; /* dark green */
        background: #d1e7dd; /* light green */
        padding: 2px 8px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
    }
    .ineligible-badge {
        color: #842029; /* dark red */
        background: #f8d7da; /* light red */
        padding: 2px 8px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
    }
    .trial-meta {
        font-size: 0.95rem;
        line-height: 1.4;
        margin-bottom: 0.25rem;
    }
    .small-muted {
        color: #6c757d;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------- Header -----------------------------------
st.title("🧬 HER2+ Breast Cancer Trial Matcher")
st.markdown(
    "Fully local AI tool that finds and screens recruiting clinical trials "
    "using semantic search + local Ollama LLM as a Senior Oncologist."
)

# ------------------------------- Sidebar Inputs ------------------------------
with st.sidebar:
    st.header("Patient Profile")
    default_profile = (
        "55 year old female with stage 2 HER2-positive breast cancer, no prior treatment"
    )
    patient_profile: str = st.text_area(
        label="Describe the patient",
        value=default_profile,
        height=140,
        help="Age, sex, stage, receptor status, prior therapies, comorbidities, etc.",
    )

    st.divider()

    top_k: int = st.slider(
        label="Number of results to show",
        min_value=5,
        max_value=15,
        value=10,
        step=1,
    )

    only_recruiting: bool = st.checkbox(
        label="Only recruiting trials",
        value=True,
    )

    min_year: int = st.slider(
        label="Trials started after year",
        min_value=2018,
        max_value=2025,
        value=2022,
        step=1,
    )

    st.divider()
    find_button = st.button(
        label="🔎 Find Matching Trials",
        type="primary",
        use_container_width=True,
    )

# ----------------------------- Session State Keys -----------------------------
if "screened_results" not in st.session_state:
    st.session_state["screened_results"] = []
if "last_params" not in st.session_state:
    st.session_state["last_params"] = {}

# --------------------------------- Execution ---------------------------------
if find_button:
    with st.spinner("Searching 500+ trials and screening with local AI oncologist..."):
        try:
            # We over-fetch to improve screening selection quality
            raw_matches = search_trials(
                query_text=patient_profile,
                top_k=top_k * 2,
                only_recruiting=only_recruiting,
                min_year=min_year,
            )

            screened = screen_trials(
                patient_profile=patient_profile,
                matches=raw_matches,
                max_to_screen=top_k * 2,
                debug=False,
            )

            # Limit to requested output size
            final_results = screened[:top_k]
            st.session_state["screened_results"] = final_results
            st.session_state["last_params"] = {
                "patient_profile": patient_profile,
                "top_k": top_k,
                "only_recruiting": only_recruiting,
                "min_year": min_year,
            }
        except Exception as e:
            st.error(
                "There was an error while searching or screening. "
                "Ensure Ollama is running locally and the ChromaDB has been ingested.\n\n"
                f"Details: {e}"
            )

# --------------------------------- Results UI --------------------------------
results: t.List[dict] = st.session_state.get("screened_results", [])
params = st.session_state.get("last_params", {})

if results:
    eligible_count = sum(1 for r in results if r.get("eligible"))
    st.success(
        f"Found {eligible_count} eligible out of {len(results)} screened trials."
    )

    for idx, trial in enumerate(results, start=1):
        nct_id = trial.get("nct_id", "")
        title = trial.get("title", "Untitled Study")
        status = trial.get("overall_status", "Unknown")
        phase = trial.get("phase", "Unknown")
        start_date = trial.get("start_date", "Unknown")
        locations = trial.get("locations", "Unknown")
        score = trial.get("similarity_score", 0.0)
        eligible = bool(trial.get("eligible", False))
        explanation = trial.get("eligibility_explanation", "")
        snippet = trial.get("eligibility_snippet", "")

        badge_html = (
            f"<span class='eligible-badge'>✅ Eligible</span>" if eligible
            else f"<span class='ineligible-badge'>❌ Ineligible</span>"
        )

        header = f"#{idx} · {title} · {nct_id} "
        with st.expander(header + "  " + badge_html, expanded=False):
            st.markdown(badge_html, unsafe_allow_html=True)

            col1, col2 = st.columns(2)
            with col1:
                st.markdown(
                    f"<div class='trial-meta'><b>Phase:</b> {phase}</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"<div class='trial-meta'><b>Status:</b> {status}</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"<div class='trial-meta'><b>Start:</b> {start_date}</div>",
                    unsafe_allow_html=True,
                )
            with col2:
                st.markdown(
                    f"<div class='trial-meta'><b>Locations:</b> {locations}</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"<div class='small-muted'>Similarity score: {score:.4f}</div>",
                    unsafe_allow_html=True,
                )

            st.markdown(
                f"[Open on ClinicalTrials.gov](https://clinicaltrials.gov/study/{nct_id})",
            )

            if explanation:
                st.info(explanation)
            if snippet:
                st.caption(snippet)

elif params:
    st.warning(
        "No matching trials found with the current filters. "
        "Try widening dates or disabling 'Only recruiting'."
    )
else:
    st.caption(
        "Use the sidebar to enter a patient profile and click "
        "'Find Matching Trials' to begin."
    )

# ----------------------------------- Footer ----------------------------------
st.divider()
st.caption(
    "Experimental tool • Data from ClinicalTrials.gov • Always verify eligibility with your oncologist"
)
