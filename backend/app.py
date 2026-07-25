"""
app.py — FastAPI Application Entry Point
========================================
Resume Analyzer API: Classification + Job Recommendation
MCA Project | AI-Powered Resume Analysis using NLP & Ensemble Learning
"""

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

import inference  # our ML logic lives here

# ---------------------------------------------------------------------------
# App Initialization
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Resume Analyzer API",
    description=(
        "AI-Powered Resume Classification and Job Recommendation System "
        "using NLP and Ensemble Learning (RF + LR Soft Voting)"
    ),
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# CORS — Allow all origins (fine for academic/local projects)
# ---------------------------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # allow any frontend to call this API
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Startup — Load ML artifacts once when the server starts
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def startup_event():
    """Load models, vectorizer, encoder, and data on server start."""
    print("🔄  Loading ML artifacts...")
    inference.load_artifacts()
    print("✅  Artifacts loaded. Server is ready.")

# ---------------------------------------------------------------------------
# Request / Response Models (Pydantic keeps input validation clean)
# ---------------------------------------------------------------------------

class ResumeInput(BaseModel):
    """Input: raw resume text as a plain string."""
    resume_text: str

    class Config:
        json_schema_extra = {
            "example": {
                "resume_text": (
                    "Python developer with 3 years of experience in Django, "
                    "REST APIs, PostgreSQL, and machine learning using scikit-learn."
                )
            }
        }

class RecommendInput(BaseModel):
    """Input for job recommendations. Optional top_n (default 5)."""
    resume_text: str
    top_n: Optional[int] = 5

    class Config:
        json_schema_extra = {
            "example": {
                "resume_text": "Experienced data scientist skilled in Python, pandas, and TensorFlow.",
                "top_n": 5
            }
        }

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", tags=["General"])
def root():
    """Root route — confirms the API is alive."""
    return {
        "message": "Welcome to the Resume Analyzer API 🚀",
        "project": "AI-Powered Resume Classification & Job Recommendation",
        "model": "RF + LR Soft Voting Ensemble",
        "accuracy": "75.86%",
        "endpoints": {
            "health":    "GET  /health",
            "predict":   "POST /predict",
            "recommend": "POST /recommend",
            "docs":      "GET  /docs",
        },
    }


@app.get("/health", tags=["General"])
def health_check():
    """Health check — confirms models are loaded."""
    if not inference.artifacts_loaded():
        raise HTTPException(status_code=503, detail="ML artifacts not loaded yet.")
    return {
        "status": "ok",
        "models_loaded": True,
        "vectorizer_loaded": True,
    }


@app.post("/predict", tags=["ML"])
def predict(payload: ResumeInput):
    """
    Predict the job category for a given resume.

    Returns:
        predicted_category  — top predicted job domain
        confidence          — model confidence (0–1)
        top3_predictions    — list of {category, confidence}
        extracted_skills    — list of matched skills
        skill_count         — number of skills found
        cosine_similarity   — similarity to nearest training sample
    """
    text = payload.resume_text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="resume_text cannot be empty.")

    try:
        result = inference.predict_resume(text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

    return result


@app.post("/recommend", tags=["ML"])
def recommend(payload: RecommendInput):
    """
    Recommend top job postings for a given resume.

    Returns a list of jobs, each with:
        job_title         — job title from the dataset
        cosine_similarity — TF-IDF cosine similarity to the resume
        ats_score         — matched-skills ratio (0–1)
        hybrid_score      — weighted combination of similarity + ATS
        matched_skills    — skills found in both resume and job
        missing_skills    — skills the job needs that resume lacks
    """
    text = payload.resume_text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="resume_text cannot be empty.")

    top_n = max(1, min(payload.top_n or 5, 20))  # clamp between 1 and 20

    try:
        result = inference.recommend_jobs(text, top_n=top_n)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Recommendation failed: {str(e)}")

    return {"recommendations": result, "count": len(result)}


# ---------------------------------------------------------------------------
# Run directly with: python app.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)