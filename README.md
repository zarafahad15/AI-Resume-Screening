# AI Reasume Screening System

An end-to-end **Machine Learning & NLP pipeline** for **automated résumé screening** and **candidate ranking** against a given job description.

Built to demonstrate **practical ML engineering skills** — from text ingestion and embedding generation to ranking, evaluation, and API deployment.

---

## 🧩 1. System Overview

This project implements an **AI-powered résumé matcher** that:

* Parses and cleans résumé text (PDF/TXT)
* Generates **semantic embeddings** using transformer-based models
* Computes **similarity scores** between each résumé and a job description
* Produces **ranked candidate lists** based on content relevance

It’s modular, scalable, and designed with real-world production best practices.

---

## 🧱 2. Architecture

```
📁 ai_resume_screening/
│
├── data/
│   ├── resumes/               # Raw résumés (.pdf/.txt)
│   ├── job_descriptions/      # Job description text files
│   └── processed/             # Optional preprocessed data
│
├── src/
│   ├── data_loader.py         # Data ingestion (PDF → text)
│   ├── feature_extraction.py  # Embedding generation (SentenceTransformer)
│   ├── ranker.py              # Similarity scoring & ranking
│   ├── model.py               # Pipeline orchestrator
│   ├── app.py                 # FastAPI interface
│   └── utils.py               # Helpers (cleaning, normalization)
│
├── notebooks/EDA.ipynb        # Optional analysis & debugging
├── requirements.txt
└── README.md
```

---

## ⚙️ 3. Tech Stack

| Component   | Technology                                                          |
| ----------- | ------------------------------------------------------------------- |
| Language    | Python 3.10+                                                        |
| NLP Model   | [SentenceTransformers – `all-MiniLM-L6-v2`](https://www.sbert.net/) |
| ML Library  | scikit-learn, numpy                                                 |
| PDF Parsing | PyPDF2                                                              |
| API Layer   | FastAPI + Uvicorn                                                   |
| Optional UI | Streamlit (future enhancement)                                      |

---

## 🚀 4. Installation

```bash
git clone https://github.com/<yourname>/ai_resume_screening.git
cd ai_resume_screening
pip install -r requirements.txt
```

---

## ▶️ 5. Usage

### **Run Locally (CLI Mode)**

```bash
python src/model.py
```

* Place candidate résumés under `data/resumes/`
* Place the target job description under `data/job_descriptions/`
* Example: `data/job_descriptions/data_scientist.txt`

Output:

```
📊 Candidate Ranking:
1. resume_jane_doe.pdf → Match Score: 0.842
2. resume_john_smith.pdf → Match Score: 0.802
3. resume_alex_lee.pdf → Match Score: 0.734
```

---

### **Run as REST API**

```bash
uvicorn src.app:app --reload
```

**Endpoint:**

```
POST /screen
```

**Payload:**

* 1× Job Description (`UploadFile`)
* n× Résumés (`list[UploadFile]`)

**Response:**

```json
{
  "rankings": [
    ["resume_jane_doe.pdf", 0.842],
    ["resume_john_smith.pdf", 0.802]
  ]
}
```

---

## 🧠 6. ML Pipeline Breakdown

| Stage                      | Description                                                             |
| -------------------------- | ----------------------------------------------------------------------- |
| **Data Ingestion**         | Load PDFs/TXT files and extract clean text using `PyPDF2`               |
| **Preprocessing**          | Normalize spaces, remove symbols, ensure UTF-8 encoding                 |
| **Embedding Generation**   | Use Sentence-BERT (MiniLM) to obtain dense semantic vectors             |
| **Similarity Computation** | Compute cosine similarity between résumé and job-description embeddings |
| **Ranking & Scoring**      | Sort candidates by similarity score in descending order                 |
| **Output Layer**           | Print results (CLI) or return via REST API                              |

---

## 📊 7. Evaluation (Optional)

If labeled HR feedback is available (e.g., “interviewed”, “shortlisted”, “rejected”), integrate standard ranking metrics:

* **Precision@K**
* **NDCG (Normalized Discounted Cumulative Gain)**
* **Spearman’s Rank Correlation**

These can be implemented in `notebooks/EDA.ipynb` or as an additional evaluation module.

---

## 🔧 8. Extensibility

| Enhancement                     | Description                                                              |
| ------------------------------- | ------------------------------------------------------------------------ |
| **LLM Summarization**           | Summarize résumés or JDs using GPT-5 or Claude embeddings                |
| **NER-based Skill Extraction**  | Use spaCy or transformers to extract technical skills and certifications |
| **Weight Tuning**               | Introduce weighted scoring (skills > experience > education)             |
| **Bias Mitigation**             | Pre-process text to anonymize names, gender, and demographics            |
| **Vector Database Integration** | Store résumé embeddings in FAISS / Pinecone for real-time search         |
| **UI Layer**                    | Streamlit dashboard for HR-friendly candidate review                     |

---

## ☁️ 9. Deployment Options

| Environment       | Method                                                          |
| ----------------- | --------------------------------------------------------------- |
| **Local Dev**     | FastAPI + Uvicorn                                               |
| **Containerized** | Dockerfile + AWS ECS / GCP Cloud Run                            |
| **Serverless**    | AWS Lambda via Zappa / API Gateway                              |
| **Searchable DB** | Embed résumés → store in FAISS / Pinecone for semantic querying |

---

## 🧑‍💻 10. Engineering Notes

* **Model Size/Performance Trade-off:** `all-MiniLM-L6-v2` offers strong semantic coverage with low latency (~40 ms/encoding).
* **Scalability:** Batch-encode résumés to avoid per-document overhead.
* **Memory Optimization:** Stream PDF text extraction rather than loading full files into memory for large datasets.
* **Compliance:** Ensure résumé storage complies with **GDPR** / **EEOC** regulations when handling personal data.
* **Testing:** Unit-test data parsing and ranking logic before integrating LLM modules.

---

## 🧾 11. Example Output

```
🔹 Loading data...
✅ Loaded 5 resumes.
🔹 Ranking candidates...

📊 Candidate Ranking:
1. resume_jane_doe.pdf → Match Score: 0.842
2. resume_john_smith.pdf → Match Score: 0.802
3. resume_alex_lee.pdf → Match Score: 0.734
```

---

## 🧭 12. Future Directions

* Fine-tune SentenceTransformer embeddings on labeled HR data
* Introduce **multi-criteria ranking** (skills, tenure, location)
* Implement **feedback loop** from recruiters to continuously improve model
* Integrate with **ATS systems** via REST APIs
==============================================================
