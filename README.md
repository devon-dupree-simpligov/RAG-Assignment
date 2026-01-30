# RAG Assignment — SimpliGov API Q&A

A **naive RAG** implementation that answers questions using the **SimpliGov API documentation** (PDFs in `docs/`). Chunk, embed, store in MongoDB Atlas, retrieve top-k chunks, and generate answers with an LLM.

## What You'll Find

| Component | Description |
|-----------|-------------|
| **Naive RAG** | Chunk PDFs → embed with OpenAI → store in MongoDB Atlas Vector Search → retrieve by similarity → generate answer with LLM |
| **Evaluation** | Groundedness eval (LLM-as-judge) to check answers are supported by the retrieved context |

**Pipeline**:

```
PDFs (docs/) → Chunk → Embed → MongoDB Atlas → Query → Retrieve Top-K → Generate Answer
```

## Tech Stack

- **Vector store**: MongoDB Atlas (Vector Search)
- **Embeddings / LLM**: OpenAI (`text-embedding-3-small`, `gpt-4o-mini`)
- **Framework**: LangChain
- **PDFs**: PyPDF + LangChain loaders/splitters

## Quick Start

### 1. Setup environment

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure environment

Create a `.env` file in the **project root** (same folder as `requirements.txt`):

```env
# Required
OPENAI_API_KEY=your_openai_key
MONGO_DB_URL=mongodb+srv://user:pass@cluster.mongodb.net/

# Optional — LangSmith tracing (set LANGCHAIN_TRACING_V2=true to enable)
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_key
LANGCHAIN_PROJECT=rag-assignment
```

All of these can live in `.env`; the app needs `OPENAI_API_KEY` and `MONGO_DB_URL`. The LangSmith variables are only used when tracing is enabled.

### 3. Ingest and run

From the project root:

```bash
# Ingest PDFs from docs/ into MongoDB (chunk, embed, store)
cd naive-rag
python ingestion.py

# Ask questions (interactive or example questions)
python generation.py
```

Run from **inside `naive-rag`** so that `constants` and `retrieval` resolve correctly.

---

## Project structure

```
RAG-Assignment/
├── docs/                    # SimpliGov API PDFs (input corpus)
├── naive-rag/
│   ├── constants/
│   │   ├── config.py        # Env, MongoDB, models, prompts, test cases, top-k
│   │   └── __init__.py
│   ├── evals/
│   │   └── groundedness.py  # Evaluate answer groundedness (LLM-as-judge)
│   ├── ingestion.py        # Load PDFs, chunk, embed, store in MongoDB
│   ├── retrieval.py        # Vector similarity search + context formatting
│   └── generation.py       # RAG pipeline: retrieve → format context → LLM
├── requirements.txt
└── README.md
```

## What each file does

| File | Role |
|------|------|
| **ingestion.py** | Finds PDFs in `docs/`, loads and chunks them, creates embeddings, and writes to MongoDB Atlas Vector Search. Run once (or after doc updates). |
| **retrieval.py** | Connects to MongoDB, runs similarity search for a query, returns top-k chunks. Also formats chunks into a single context string for the LLM. |
| **generation.py** | End-to-end RAG: takes a question → retrieves docs → builds context → calls LLM → returns answer + sources (file, page). Supports example questions and interactive mode. |
| **evals/groundedness.py** | For each test question: retrieve → generate answer → use a second LLM to judge whether the answer is grounded in the context. Reports grounded vs not grounded and reasoning. |
| **constants/config.py** | Single place for env vars (e.g. `OPENAI_API_KEY`, `MONGO_DB_URL`), MongoDB settings, model names, temperature, top-k, RAG prompt, and test cases. |

## Running the pipeline

```bash
cd naive-rag
```

**Ingest** (required before generation):

```bash
python ingestion.py
```

**Generation** (Q&A):

```bash
python generation.py
# Choose an example question (1–3), enter 'i' for interactive, or type your own question.
```

**Groundedness evaluation**:

```bash
python evals/groundedness.py              # Run on all test cases
python evals/groundedness.py -k 3         # Use top-3 docs per query
python evals/groundedness.py --question "How do I authenticate?"  # Single question
python evals/groundedness.py --output results.json  # Save summary to JSON
```

**Retrieval sanity check** (optional):

```bash
python retrieval.py   # Runs a sample query and prints retrieved docs + formatted context
```

## Requirements

- Python 3.x with `venv`
- OpenAI API key
- MongoDB Atlas cluster with Vector Search enabled and index created (see LangChain + MongoDB Atlas docs for index definition)
- PDFs in `docs/` (SimpliGov API documentation)

## Configuration

All config lives in `naive-rag/constants/config.py`:

- **OPENAI_API_KEY**, **MONGO_DB_URL** — from environment (e.g. `.env`)
- **DEFAULT_TOP_K** — number of chunks to retrieve per query (default: 5)
- **DB_NAME**, **COLLECTION_NAME**, **INDEX_NAME** — MongoDB database, collection, and vector index name
- **GENERATION_MODEL**, **JUDGE_MODEL**, **TEMPERATURE** — OpenAI model and temperature for generation and groundedness judge
- **RAG_PROMPT_TEMPLATE** — system/instruction prompt for the RAG LLM
- **TEST_CASES**, **EXAMPLE_QUESTIONS** — eval and demo questions

Change behavior by editing `config.py` and re-running ingestion/generation/evals as needed.
