# RAG Stage 1 — Classic RAG over your docs

> Build #1 · ~75 minutes · LangChain + Chroma + Ollama

A minimal, end-to-end Retrieval-Augmented Generation pipeline with a Streamlit UI featuring two views: **Ingest** and **Ask**.

## The LangChain Pipeline

| Phase | Component | Role |
|-------|-----------|------|
| Indexing | Document Loaders | Get docs in |
| Indexing | Text Splitters | Chunk them |
| Indexing | Embeddings | Text → vectors |
| Indexing | Vector Stores | Store the vectors |
| Query | Retrievers | Find relevant chunks |
| Query | Prompts | Package question + context |
| Query | ChatModel | Call the LLM |
| Query | Output Parsers | Extract the answer |

## Prerequisites

1. [Ollama](https://ollama.com) installed and running:
   ```bash
   ollama serve
   ```
2. Pull the required models:
   ```bash
   ollama pull nomic-embed-text   # ~270 MB, pulled on first use
   ollama pull llama3.2
   ```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### Ingest documents (CLI)

```bash
python ingest.py --source ./docs --chunk-size 500 --chunk-overlap 50
```

Chunk size is exposed as a configurable parameter — experiment with different sizes to see how it affects retrieval quality.

### Ask a question (CLI)

```bash
python query.py "What is the annual leave policy?"
```

### Streamlit UI

```bash
streamlit run app.py
```

Opens two tabs:
- **Ingest** — upload files, tune chunk size/overlap, ingest into Chroma
- **Ask** — type a question, get an answer with source chunks shown

> **Note:** No memory in Stage 1. Each question stands alone — no conversation history, no follow-ups.

## Configuration

Edit `config.py` to change defaults:

| Setting | Default | Description |
|---------|---------|-------------|
| `CHUNK_SIZE` | 500 | Tokens per chunk |
| `CHUNK_OVERLAP` | 50 | Overlap between chunks |
| `TOP_K` | 3 | Chunks retrieved per query |
| `EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `LLM_MODEL` | `llama3.2` | Ollama LLM |

## Project Structure

```
.
├── app.py          # Streamlit UI (Ingest + Ask views)
├── ingest.py       # Load → chunk → embed → store
├── query.py        # Embed → retrieve → prompt → answer
├── config.py       # Shared configuration
└── requirements.txt
```
