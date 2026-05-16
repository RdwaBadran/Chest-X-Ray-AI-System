# 🫁 Chest X-Ray Intelligence System — DSAI 413 Assignment 2

A dual-mode multimodal AI system for chest X-ray analysis using **Groq API** (free tier).

| Mode | Description | Models |
|------|-------------|--------|
| **A — Report Generation** | X-ray image → structured radiology report | Llama 4 Scout (vision) |
| **B — Clinical QA (RAG)** | Image + question → grounded answer | Llama 4 Scout + Llama 3.3 70B |

---

## Architecture

```
chest_xray_ai/
├── app.py                          ← Gradio demo (entry point)
├── src/
│   ├── models/
│   │   └── groq_client.py          ← Shared Groq API client
│   ├── report_generation/
│   │   └── generator.py            ← Mode A: report gen logic
│   ├── qa/
│   │   └── rag_pipeline.py         ← Mode B: RAG QA pipeline
│   ├── retrieval/
│   │   └── vector_store.py         ← ChromaDB + sentence-transformers
│   └── evaluation/
│       └── metrics.py              ← ROUGE-L, BLEU-1
├── scripts/
│   ├── create_qa_dataset.py        ← Generate synthetic QA pairs
│   └── evaluate_models.py          ← Batch evaluation
├── data/
│   ├── samples/                    ← Drop .json case files here
│   └── qa_dataset/                 ← Output of create_qa_dataset.py
├── requirements.txt
└── .env.example
```

### Models Used

| Model | API ID | Role |
|-------|--------|------|
| **Llama 4 Scout** | `meta-llama/llama-4-scout-17b-16e-instruct` | Vision model — sees X-ray images, generates reports, describes images for retrieval |
| **Llama 3.3 70B** | `llama-3.3-70b-versatile` | Text model — grounded QA answering, model comparison baseline, QA dataset generation |
| **all-MiniLM-L6-v2** | Local (sentence-transformers) | Text embeddings for ChromaDB vector store |

### RAG Pipeline (Mode B)

```
Upload X-ray
    │
    ▼
Llama 4 Scout → image description (text)
    │
    ▼
all-MiniLM-L6-v2 → embed description
    │
    ▼
ChromaDB → retrieve top-k similar cases
    │
    ▼
Llama 3.3 70B → grounded answer (context + question)
    │
    ▼
Answer + confidence + retrieved context
```

### QA Dataset Creation

Since no QA dataset was provided, we generate one synthetically:

1. Take each radiology report from the dataset
2. Feed it to **Llama 3.3 70B** with a structured prompt
3. The model generates 5 clinical Q&A pairs per report covering:
   - **finding_detection** — "Is there pleural effusion?"
   - **severity** — "How severe is the consolidation?"
   - **diagnosis** — "What is the most likely diagnosis?"
   - **comparison** — "Are the lungs clear?"
   - **recommendation** — "What follow-up is recommended?"
4. Output is saved as `data/qa_dataset/qa_dataset.json`

---

## Setup & Run — Step by Step

### Step 1 — Get a Free Groq API Key

1. Go to **https://console.groq.com**
2. Sign up (free, no credit card needed)
3. Click **"API Keys"** → **"Create API Key"**
4. Copy the key (starts with `gsk_…`)

---

### Step 2 — Clone the Repository

```bash
# Clone your repo (replace with your GitHub URL after pushing)
git clone https://github.com/YOUR_USERNAME/chest-xray-ai.git
cd chest-xray-ai
```

---

### Step 3 — Create a Virtual Environment

```bash
# Create
python -m venv venv

# Activate — Linux/Mac
source venv/bin/activate

# Activate — Windows
venv\Scripts\activate
```

---

### Step 4 — Install Dependencies

```bash
pip install -r requirements.txt
```

> ⚠️ `sentence-transformers` and `chromadb` will download ~90 MB on first run.  
> This is a one-time download and requires no GPU.

---

### Step 5 — Set Your API Key

```bash
# Linux / Mac
cp .env.example .env
# Open .env in any editor and paste your key:
#   GROQ_API_KEY=gsk_your_key_here

# OR set it directly in terminal (Linux/Mac)
export GROQ_API_KEY=gsk_your_key_here

# Windows (PowerShell)
$env:GROQ_API_KEY="gsk_your_key_here"

# Windows (Command Prompt)
set GROQ_API_KEY=gsk_your_key_here
```

---

### Step 6 — (Optional) Generate QA Dataset

```bash
# Uses built-in sample reports — works without any input file
python scripts/create_qa_dataset.py

# OR with your own CSV (needs columns: image_id, text)
python scripts/create_qa_dataset.py --input data/reports.csv --max_samples 200
```

Output: `data/qa_dataset/qa_dataset.json`

---

### Step 7 — Run the Demo App

```bash
python app.py
```

Then open your browser at **http://localhost:7860**

---

### Step 8 — (Optional) Run Evaluation

```bash
# Make sure you ran create_qa_dataset.py first
python scripts/evaluate_models.py --n_samples 20
```

---

## Using the App

### Mode A — Report Generation
1. Go to the **"📄 Mode A – Report Generation"** tab
2. Upload any chest X-ray image (PNG, JPG)
3. Choose model: `llama4-scout` (recommended) or `llama3-70b`
4. Click **"Generate Report"**
5. Read the structured report with Findings + Impression

### Model Comparison Tab
1. Go to **"⚖️ Model Comparison"**
2. Upload an X-ray
3. Click **"Run Comparison"**
4. See both models' reports side by side + ROUGE-L and BLEU-1 scores

### Mode B — Clinical QA (RAG)
1. Go to **"❓ Mode B – Clinical QA (RAG)"**
2. First click **"🔄 (Re-)Build Knowledge Base Index"** (only needed once)
3. Upload an X-ray
4. Type a clinical question, e.g.:
   - "Is there evidence of pleural effusion?"
   - "What is the most likely diagnosis?"
   - "Are there any critical findings?"
5. Click **"Get Answer"**
6. See the grounded answer + retrieved similar cases

---

## Model Comparison Summary

| Dimension | Llama 4 Scout | Llama 3.3 70B |
|-----------|--------------|--------------|
| Can see X-ray? | ✅ Yes (vision model) | ❌ No (text only) |
| Report quality | High — image-grounded | Template-based |
| Speed | ~460 tok/s on Groq | ~300 tok/s on Groq |
| Best use | Report gen, image description | Grounded QA, reasoning |
| Free tier limit | 1,000 req/day | 14,400 req/day |

**Key finding:** Llama 4 Scout produces clinically grounded reports by actually reading 
the image. Llama 3.3 70B, while more powerful for reasoning, cannot see images and must 
rely on text context — making it ideal as the grounded QA answerer in the RAG pipeline 
where context is provided.

---

## GitHub Upload — Step by Step

### 1. Create a new GitHub repository

1. Go to **https://github.com/new**
2. Repository name: `chest-xray-ai` (or similar)
3. Set to **Private** (academic work)
4. Do **NOT** initialize with README (you already have one)
5. Click **"Create repository"**

### 2. Initialize git and push

```bash
# Inside the project folder
git init
git add .
git commit -m "Initial commit: DSAI 413 Assignment 2 — Chest X-Ray AI System"
git branch -M main

# Add your GitHub repo as remote (replace YOUR_USERNAME)
git remote add origin https://github.com/YOUR_USERNAME/chest-xray-ai.git

# Push
git push -u origin main
```

### 3. Add a .env reminder

The `.env` file is in `.gitignore` so your API key is never uploaded.  
Mention in your README that graders must set `GROQ_API_KEY`.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `GROQ_API_KEY not set` | Set the environment variable (Step 5) |
| `Rate limit exceeded` | Wait 1 min (free tier: 1000 req/day for vision model) |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` in your venv |
| Image too large | Resize to < 1024px before uploading |
| ChromaDB error on first run | Click "🔄 Build Knowledge Base" button in QA tab |
| `sentence-transformers` download fails | Check internet connection; model is ~90MB |
