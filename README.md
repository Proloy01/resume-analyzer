# 🤖 AI-Powered Resume Analyzer & Job Recommendation System

An AI-powered **Resume Classification and Job Recommendation System** built using **Natural Language Processing (NLP)** and **Ensemble Machine Learning**.

The system analyzes resume text, predicts the most suitable job category, extracts relevant skills, and recommends matching job opportunities based on resume-job similarity and skill matching.

> **MCA Project**  
> Developed by **Proloy Kumar Pal**

---

## 📌 Project Overview

Finding relevant jobs from a large number of job postings can be difficult and time-consuming. This project automates the process by analyzing a candidate's resume using NLP and Machine Learning.

The system can:

- Classify a resume into an appropriate job category
- Extract skills from resume text
- Calculate model confidence
- Display the top 3 predicted job categories
- Recommend relevant jobs
- Calculate resume-job cosine similarity
- Calculate ATS-style skill matching score
- Identify matched skills
- Identify missing skills
- Rank jobs using a hybrid recommendation score

---

## ✨ Features

### 🧠 Resume Classification

The trained ML model predicts the most suitable job category for a resume.

The prediction response includes:

- Predicted job category
- Confidence score
- Top 3 predictions
- Extracted skills
- Skill count
- Best cosine similarity

### 💼 Job Recommendation

The recommendation engine compares the resume against job descriptions and returns the most relevant jobs.

Each recommendation contains:

- Job title
- Cosine similarity
- ATS score
- Hybrid score
- Matched skills
- Missing skills

### 🔍 Skill Extraction

Skills are extracted using **spaCy PhraseMatcher** with a cleaned master skills dataset.

### 📊 Hybrid Recommendation

Jobs are ranked using:

```text
Hybrid Score = 0.60 × Cosine Similarity + 0.40 × ATS Score
```

This combines semantic/text similarity with actual skill overlap.

---

## 🧠 Machine Learning Pipeline

The project follows the pipeline:

```text
Raw Resume / Job Data
        ↓
Data Cleaning & NLP Preprocessing
        ↓
Skill Extraction
        ↓
TF-IDF Vectorization
        ↓
Feature Engineering
        ↓
Cosine Similarity + Skill Ratio
        ↓
Hybrid Feature Vector
        ↓
Random Forest + Logistic Regression
        ↓
Soft Voting Ensemble
        ↓
Resume Classification
        ↓
Job Recommendation
```

### Text Preprocessing

Resume text is processed using:

- Contraction expansion
- URL removal
- Email removal
- HTML tag removal
- Special-character removal
- Lowercasing
- NLTK English stopword removal
- Short-token removal
- WordNet lemmatization

### TF-IDF Features

The TF-IDF vectorizer uses:

```text
Maximum Features : 8000
N-Gram Range     : (1, 2)
Sublinear TF     : True
Stop Words       : English
Minimum DF       : 2
```

### Hybrid Feature Vector

The final classification vector contains:

```text
8000 TF-IDF Features
        +
1 Best Cosine Similarity Feature
        +
1 Skill Ratio Feature
        =
8002 Features
```

---

## 🤖 Ensemble Model

The final classifier uses a **Soft Voting Ensemble** consisting of:

- Random Forest
- Logistic Regression

Voting weights:

```text
Random Forest       : 5
Logistic Regression : 2
```

### Model Performance

The final ensemble model achieved approximately:

**75.86% test accuracy**

on the unseen test dataset.

---

## 🛠️ Tech Stack

### Machine Learning & NLP

- Python
- Scikit-learn
- spaCy
- NLTK
- TF-IDF
- NumPy
- Pandas
- SciPy

### Backend

- FastAPI
- Uvicorn
- Pydantic

### Frontend

- HTML
- CSS
- JavaScript

### Development & Analysis

- Jupyter Notebook
- VS Code
- Git
- GitHub

---

## 📂 Project Structure

```text
RESUME_ANALYZER_PROJECT/
│
├── backend/
│   ├── app.py
│   └── inference.py
│
├── dataset/
│   ├── artifacts/
│   │   ├── ensemble_model.pkl
│   │   ├── label_encoder.pkl
│   │   ├── lr_model.pkl
│   │   ├── rf_model.pkl
│   │   ├── svm_model.pkl
│   │   ├── tfidf_vectorizer.pkl
│   │   ├── max_skills_train.npy
│   │   └── ...
│   │
│   ├── processed/
│   │   ├── job_cleaned.csv
│   │   ├── resume_cleaned.csv
│   │   ├── resume_with_skills.csv
│   │   └── skills_cleaned.csv
│   │
│   ├── raw/
│   │   ├── job_dataset.csv
│   │   └── resume_dataset.csv
│   │
│   ├── skills/
│   │   └── skills_dataset.csv
│   │
│   └── preprocessing_utils (1).py
│
├── frontend/
│   ├── index.html
│   ├── script.js
│   └── style.css
│
├── notebooks/
│   ├── 01_Data_Cleaning.ipynb
│   ├── 02_Feature_Engineering.ipynb
│   └── 03_Model_Training.ipynb
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🚀 Installation

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd RESUME_ANALYZER_PROJECT
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

#### Windows

```bash
venv\Scripts\activate
```

#### macOS / Linux

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Install the spaCy English model

```bash
python -m spacy download en_core_web_sm
```

---

## ▶️ Running the Backend

From the project root:

```bash
cd backend
python app.py
```

Alternatively:

```bash
uvicorn app:app --reload
```

The API will run locally on port **8000**.

FastAPI interactive API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Check model/API status |
| POST | `/predict` | Predict resume category |
| POST | `/recommend` | Recommend relevant jobs |

### Example Prediction Request

```json
{
  "resume_text": "Python developer experienced in machine learning, pandas, scikit-learn, SQL and REST APIs."
}
```

### Example Recommendation Request

```json
{
  "resume_text": "Data scientist skilled in Python, pandas, machine learning and SQL.",
  "top_n": 5
}
```

---

## 📓 Jupyter Notebooks

The complete ML development process is available inside the `notebooks/` directory.

### `01_Data_Cleaning.ipynb`

Responsible for cleaning and preprocessing resume and job datasets.

### `02_Feature_Engineering.ipynb`

Handles TF-IDF features, skill extraction, cosine similarity and other engineered features.

### `03_Model_Training.ipynb`

Contains model training, evaluation and ensemble learning.

---

## 🔮 Future Improvements

Possible future improvements include:

- Resume PDF/DOCX direct upload
- Transformer-based embeddings
- Sentence-BERT semantic matching
- Improved ATS scoring
- More advanced skill extraction
- Larger and more diverse job datasets
- User authentication
- Resume improvement suggestions
- Cloud deployment
- Database integration

---

## 👨‍💻 Author

**Proloy Kumar Pal**

MCA Graduate / Fresher  
Interested in Python, Machine Learning, AI and Software Development

---

## 📄 Project Type

Academic MCA Project — **AI-Powered Resume Classification and Job Recommendation System Using NLP and Ensemble Learning**