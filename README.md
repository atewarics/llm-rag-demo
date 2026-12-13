# Local PDF RAG tutorial

This sample indexes PDFs from `knowledge_base_source/`, stores their embeddings
in a persistent local Chroma vector store, and retrieves relevant passages to
answer questions with a local Ollama model. The first run downloads the
embedding model; neither PDF text nor embeddings are sent to a hosted API.

## Setup

Requires Python 3.13 and [Ollama](https://ollama.com/) installed and running.
Start Ollama before pulling the model if it is not already running.

```bash
cd llm-rag-tutorial
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull llama3.2
```

Add PDF files (including PDFs in subfolders) to `knowledge_base_source/`, then
build or update the local index:

```bash
python rag.py ingest
```

Ask a question:

```bash
python rag.py query "What does the document say about ...?"
```

The command prints the retrieved excerpts and their PDF/page citations before
the generated answer. Options include `--top-k 6` and `--model llama3.2`.

The vector store is saved under `vector_store/`. Re-running ingestion updates
the indexed chunks for PDFs that are still present. The embedding model must be
the same for ingestion and queries; set `EMBEDDING_MODEL` to use another
Sentence Transformers model. Set `OLLAMA_MODEL` to change the default answer
model.

Scanned/image-only PDFs need OCR before ingestion; this example indexes
selectable text extracted by pypdf.
