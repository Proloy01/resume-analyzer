"""
inference.py — ML Model Loading & Prediction Logic
====================================================
All model I/O and prediction logic lives here.
app.py calls these functions — nothing more, nothing less.

EXACT training pipeline replicated here (notebooks 01–03):
───────────────────────────────────────────────────────────
NB1  clean_text():
     contractions.fix()
     → strip URLs / emails / HTML tags
     → keep alphanumeric + spaces only
     → lowercase
     → drop NLTK English stopwords + tokens whose len ≤ 2
     → WordNet lemmatize

NB2  TF-IDF:
     TfidfVectorizer(max_features=8000, ngram_range=(1,2),
                     sublinear_tf=True, stop_words='english', min_df=2)
     Fitted on TRAINING split only. Used via .transform() here.
     Job vectors built from 'Job_Description_clean' (pre-cleaned column).

NB3  Hybrid feature vector  ← FIXED column order, must match training:
     Feature 1: best_cosine  = max(cosine_similarity(resume_vec, job_vecs))
     Feature 2: skill_ratio  = spaCy PhraseMatcher count / max_skills_train
     Full vec: sp.hstack([tfidf(8000) | best_cosine(1) | skill_ratio(1)])
               → 8002 total features

Model: RF + LR soft-voting VotingClassifier (weights 5:2).
───────────────────────────────────────────────────────────

Artifacts used
  ensemble_model.pkl      trained VotingClassifier
  tfidf_vectorizer.pkl    fitted TF-IDF (DO NOT refit)
  label_encoder.pkl       numeric label ↔ category name
  max_skills_train.npy    scalar — training-split skill-count maximum
  skills_cleaned.csv      master skill list  (column: 'Skills')
  job_cleaned.csv         job postings       (columns: 'Job Title',
                                              'Job Description',
                                              'Job_Description_clean')
"""

import os
import re
import sys
import pickle

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics.pairwise import cosine_similarity

# ── NLTK — download quietly the first time the server starts ────────────────
import nltk
nltk.download("stopwords", quiet=True)
nltk.download("wordnet",   quiet=True)
nltk.download("omw-1.4",  quiet=True)

import contractions as _contractions_lib          # pip install contractions
from nltk.corpus import stopwords as _nltk_sw
from nltk.stem import WordNetLemmatizer

import spacy                                      # pip install spacy
from spacy.matcher import PhraseMatcher           # python -m spacy download en_core_web_sm

# ─────────────────────────────────────────────────────────────────────────────
# Path setup
#   backend/inference.py  →  parent = backend/  →  grandparent = project root
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACT_DIR  = os.path.join(BASE_DIR, "dataset", "artifacts")
PROCESSED_DIR = os.path.join(BASE_DIR, "dataset", "processed")

# ─────────────────────────────────────────────────────────────────────────────
# NLP constants — built once at import time, shared across every request
# Mirrors the module-level setup in preprocessing_utils.py (NB1)
# ─────────────────────────────────────────────────────────────────────────────
_STOP_WORDS = set(_nltk_sw.words("english"))
_lemmatizer = WordNetLemmatizer()

# ─────────────────────────────────────────────────────────────────────────────
# Global artifact store  (populated by load_artifacts at server startup)
# ─────────────────────────────────────────────────────────────────────────────
_artifacts: dict = {}


def artifacts_loaded() -> bool:
    """Returns True once load_artifacts() has run successfully."""
    return bool(_artifacts)


def load_artifacts() -> None:
    """
    Load every ML artifact from disk exactly once.
    Called automatically at server startup via app.py's @startup_event.

    Side-effects
    ─────────────
    • Builds spaCy PhraseMatcher from skills_cleaned.csv
    • Pre-vectorizes ALL 2,264 job descriptions → stored as job_vectors
      This is done once here so predict_resume() never re-vectorizes jobs.
    """
    global _artifacts

    def _pkl(name: str):
        path = os.path.join(ARTIFACT_DIR, name)
        with open(path, "rb") as f:
            return pickle.load(f)

    def _npy(name: str):
        return np.load(os.path.join(ARTIFACT_DIR, name), allow_pickle=True)

    def _csv(name: str) -> pd.DataFrame:
        return pd.read_csv(os.path.join(PROCESSED_DIR, name))

    # ── Core ML artifacts ─────────────────────────────────────────────────────
    _artifacts["model"]      = _pkl("ensemble_model.pkl")
    _artifacts["vectorizer"] = _pkl("tfidf_vectorizer.pkl")
    _artifacts["encoder"]    = _pkl("label_encoder.pkl")

    # max_skills_train: saved as np.array([value]) in NB3
    raw_ms = _npy("max_skills_train.npy")
    _artifacts["max_skills"] = float(
        raw_ms.item() if raw_ms.ndim == 0 else raw_ms.flat[0]
    )

    # ── Datasets ──────────────────────────────────────────────────────────────
    skills_df = _csv("skills_cleaned.csv")
    jobs_df   = _csv("job_cleaned.csv")
    _artifacts["jobs_df"] = jobs_df

    # Skill list — 'Skills' is the exact column name in skills_cleaned.csv
    skill_list = (
        skills_df["Skills"]
        .dropna()
        .str.lower()
        .str.strip()
        .tolist()
    )
    _artifacts["skill_list"] = skill_list

    # ── spaCy PhraseMatcher ───────────────────────────────────────────────────
    # Mirrors NB2's extract_skills_spacy() setup exactly:
    #   nlp = spacy.load('en_core_web_sm')
    #   matcher = PhraseMatcher(nlp.vocab, attr='LOWER')
    #   patterns = [nlp.make_doc(skill) for skill in skills_list]
    #   matcher.add('SKILLS', patterns)
    nlp = spacy.load("en_core_web_sm")
    _artifacts["nlp"] = nlp

    matcher  = PhraseMatcher(nlp.vocab, attr="LOWER")
    patterns = [nlp.make_doc(s) for s in skill_list if s.strip()]
    matcher.add("SKILLS", patterns)
    _artifacts["skill_matcher"] = matcher

    # ── Pre-vectorize ALL job descriptions ────────────────────────────────────
    # Training (NB2/NB3) always used:
    #   job_vectors = tfidf.transform(job_df['Job_Description_clean'].fillna(''))
    #
    # 'Job_Description_clean' is the pre-cleaned column produced by NB1's
    # clean_text() — it is used DIRECTLY (no re-cleaning needed).
    #
    # BUG FIXED: old code searched for ["description","text","Resume"…] — none
    # of these match 'Job_Description_clean', so job_col was always None and
    # best_cosine was always 0.0.
    JOB_DESC_COL = "Job_Description_clean"
    if JOB_DESC_COL not in jobs_df.columns:
        raise RuntimeError(
            f"Column '{JOB_DESC_COL}' not found in job_cleaned.csv.\n"
            f"Available columns: {list(jobs_df.columns)}"
        )

    job_texts = jobs_df[JOB_DESC_COL].fillna("").tolist()
    _artifacts["job_vectors"]  = _artifacts["vectorizer"].transform(job_texts)
    _artifacts["job_desc_col"] = JOB_DESC_COL

    # ── Startup confirmation ──────────────────────────────────────────────────
    vocab_size = len(_artifacts["vectorizer"].vocabulary_)
    n_classes  = len(_artifacts["encoder"].classes_)
    n_jobs     = _artifacts["job_vectors"].shape[0]

    print(f"   ✔ Ensemble model      : loaded")
    print(f"   ✔ TF-IDF vectorizer   : {vocab_size:,} vocab  "
          f"(expect 8000 features)")
    print(f"   ✔ Label encoder       : {n_classes} categories")
    print(f"   ✔ Max skills constant : {_artifacts['max_skills']}")
    print(f"   ✔ Skill list          : {len(skill_list):,} skills "
          f"(spaCy PhraseMatcher ready)")
    print(f"   ✔ Job vectors         : ({n_jobs}, {vocab_size}) pre-vectorized")
    print(f"   Feature vector size   : {vocab_size + 2} "
          f"= {vocab_size} TF-IDF + 1 cosine + 1 skill_ratio")


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _clean_text(text: str) -> str:
    """
    EXACT replica of clean_text() from preprocessing_utils.py (NB1).

    Every step must stay in this order — changing any step breaks
    the match with the TF-IDF vocabulary learned at training time.

    Steps
    ──────
    1. contractions.fix()          "don't" → "do not"
    2. Strip URLs                  http://… / www.…
    3. Strip email addresses       name@domain.com
    4. Strip HTML tags             <br>, <p>, …
    5. Remove non-alphanumeric     keep letters, digits, spaces only
    6. Lowercase
    7. Tokenize → drop NLTK English stopwords + tokens with len ≤ 2
    8. WordNet lemmatize each surviving token
    """
    if not isinstance(text, str) or not text.strip():
        return ""
    text = _contractions_lib.fix(text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)   # URLs
    text = re.sub(r"\S+@\S+", " ", text)             # emails
    text = re.sub(r"<[^>]+>", " ", text)             # HTML tags
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)     # non-alphanumeric
    text = text.lower()
    tokens = text.split()
    tokens = [t for t in tokens if t not in _STOP_WORDS and len(t) > 2]
    tokens = [_lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)


def _extract_skills(cleaned_text: str) -> list[str]:
    """
    Extract skills via spaCy PhraseMatcher.

    Mirrors NB2's extract_skills_spacy() exactly:
        doc     = nlp(text[:100_000])
        matches = matcher(doc)
        return list(set(doc[s:e].text.lower() for _, s, e in matches))

    Input must be already-cleaned text (output of _clean_text).
    The matcher uses attr='LOWER' so it matches case-insensitively
    against the cleaned (lowercase) tokens.
    """
    if not cleaned_text.strip():
        return []
    nlp     = _artifacts["nlp"]
    matcher = _artifacts["skill_matcher"]
    doc     = nlp(cleaned_text[:100_000])
    matches = matcher(doc)
    return list(set(doc[s:e].text.lower() for _, s, e in matches))


def _vectorize(cleaned_text: str):
    """TF-IDF transform of a single cleaned string. Returns sparse (1, vocab)."""
    return _artifacts["vectorizer"].transform([cleaned_text])


def _skill_norm(skill_count: int) -> float:
    """
    Normalize skill count by the training-split maximum.
    NB3: skill_ratio_train = skill_counts_train / max_skills_train
    """
    max_s = _artifacts["max_skills"]
    if max_s == 0:
        return 0.0
    return min(skill_count / max_s, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# Public API functions
# ─────────────────────────────────────────────────────────────────────────────

def predict_resume(resume_text: str) -> dict:
    """
    Classify a resume into a job category.

    Feature vector matches NB3's build_hybrid_matrix() exactly:
      [ tfidf (8000) | best_cosine (1) | skill_ratio (1) ]  →  8002 cols

    Returns
    ───────
    predicted_category  top predicted job domain
    confidence          model confidence (0–1)
    top3_predictions    list of {category, confidence}
    extracted_skills    skills found by spaCy PhraseMatcher
    skill_count         number of skills found
    cosine_similarity   max cosine similarity to any job description
    """
    model    = _artifacts["model"]
    encoder  = _artifacts["encoder"]
    job_vecs = _artifacts["job_vectors"]   # (2264, 8000), pre-vectorized once

    # ── Step 1: Clean — identical pipeline to training ────────────────────────
    cleaned = _clean_text(resume_text)

    # ── Step 2: TF-IDF — 8000 features ───────────────────────────────────────
    # vec_tfidf is NEVER overwritten — it stays (1, 8000) throughout
    vec_tfidf = _vectorize(cleaned)

    # ── Step 3: best_cosine feature ───────────────────────────────────────────
    # NB3: sim_test = cosine_similarity(X_tfidf_test, job_vectors)
    #      best_cosine_test = sim_test.max(axis=1)
    # Uses pre-vectorized job_vecs (Job_Description_clean column).
    # Both vec_tfidf and job_vecs are (*, 8000) — shapes match.
    sims        = cosine_similarity(vec_tfidf, job_vecs)[0]   # (2264,)
    best_cosine = float(np.max(sims))

    # ── Step 4: skill_ratio feature ───────────────────────────────────────────
    # NB3: skill_ratio = skill_count / max_skills_train
    skills      = _extract_skills(cleaned)
    skill_count = len(skills)
    skill_ratio = _skill_norm(skill_count)

    # ── Step 5: Assemble hybrid feature vector ────────────────────────────────
    # NB3 build_hybrid_matrix():
    #   extra = np.column_stack([cosine_col, skill_col])   # (n, 2)
    #   return sp.hstack([tfidf_mat, sp.csr_matrix(extra)])
    #
    # vec_aug is a NEW object — vec_tfidf is unchanged.
    extra   = np.array([[best_cosine, skill_ratio]])          # (1, 2)
    vec_aug = sp.hstack([vec_tfidf, sp.csr_matrix(extra)], format="csr")
    # vec_aug.shape == (1, 8002) — must equal model.n_features_in_

    # ── Step 6: Predict ───────────────────────────────────────────────────────
    probs      = model.predict_proba(vec_aug)[0]   # (24,) — one per category
    pred_idx   = int(np.argmax(probs))
    confidence = float(probs[pred_idx])

    predicted_category = encoder.inverse_transform([pred_idx])[0]

    top3_idx = np.argsort(probs)[::-1][:3]
    top3 = [
        {
            "category":   encoder.inverse_transform([i])[0],
            "confidence": round(float(probs[i]), 4),
        }
        for i in top3_idx
    ]

    return {
        "predicted_category": predicted_category,
        "confidence":         round(confidence, 4),
        "top3_predictions":   top3,
        "extracted_skills":   skills,
        "skill_count":        skill_count,
        "cosine_similarity":  round(best_cosine, 4),
    }


def recommend_jobs(resume_text: str, top_n: int = 5) -> list[dict]:
    """
    Recommend the top-N most relevant job postings for a resume.

    Hybrid score matches NB2's hybrid_score():
        hybrid = 0.60 × cosine_similarity + 0.40 × ats_score
        (ats_score = fraction of job skills the resume covers, 0–1)

    Performance note
    ─────────────────
    Cosine scores for all 2,264 jobs are computed in one matrix operation.
    spaCy is only called on jobs that pass the cos ≥ 0.05 filter, matching
    the same filter in the training notebook's recommend_jobs().
    """
    jobs_df      = _artifacts["jobs_df"]
    job_vecs     = _artifacts["job_vectors"]      # (2264, 8000)
    job_desc_col = _artifacts["job_desc_col"]     # 'Job_Description_clean'
    JOB_TITLE    = "Job Title"                    # exact column from CSV

    # ── Clean and vectorize the resume ────────────────────────────────────────
    cleaned       = _clean_text(resume_text)
    resume_vec    = _vectorize(cleaned)            # (1, 8000)
    resume_skills = set(_extract_skills(cleaned))

    # ── One-shot cosine against all jobs (fast vectorized op) ─────────────────
    cos_sims = cosine_similarity(resume_vec, job_vecs)[0]   # (2264,)

    # ── Build result rows ─────────────────────────────────────────────────────
    results = []
    for i in range(len(jobs_df)):
        cos_sim = float(cos_sims[i])

        # Skip low-similarity jobs — mirrors training notebook filter
        if cos_sim < 0.05:
            continue

        row = jobs_df.iloc[i]

        # Extract skills from pre-cleaned job description (no re-cleaning).
        # Training: j_skills = extract_skills_spacy(job_row['Job_Description_clean'])
        job_skills = set(_extract_skills(str(row.get(job_desc_col, ""))))
        if len(job_skills) < 3:
            continue   # skip jobs where skill extraction yielded too little

        matched   = resume_skills & job_skills
        missing   = job_skills - resume_skills
        ats_score = len(matched) / len(job_skills)   # 0–1

        # NB2 hybrid_score(cosine, ats, w_cosine=0.60, w_ats=0.40)
        # Training's ats_score is 0-100, divided by 100 inside hybrid_score().
        # Here ats_score is already 0-1, so weights apply directly.
        hybrid = 0.60 * cos_sim + 0.40 * ats_score

        results.append({
            "job_title":         str(row.get(JOB_TITLE, f"Job #{i+1}")),
            "cosine_similarity": round(cos_sim, 4),
            "ats_score":         round(ats_score, 4),
            "hybrid_score":      round(hybrid, 4),
            "matched_skills":    sorted(matched),
            "missing_skills":    sorted(missing),
        })

    results.sort(key=lambda x: x["hybrid_score"], reverse=True)
    return results[:top_n]