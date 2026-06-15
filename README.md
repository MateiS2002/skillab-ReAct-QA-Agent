# SkillLab LangGraph Data Reader Agent

Homework project for the SkillLab AI Agent Development course.

This version implements a LangGraph-based Data Reader and Supervisor agent. It extends the previous RAG document analyst into a typed graph with nodes, conditional edges, retry/fallback behavior, shared state, worker delegation, and LLM-based postprocessing.

## Assignment Scope

Homework 3 asks for two connected parts:

1. Build a Data Reader agent with typed state, nodes, conditional routing, retry, and fallback.
2. Extend the Data Reader into a multi-agent orchestration system with a Supervisor, shared state, worker results, and error handling.

This project implements that flow with:

- a LangGraph `DataReaderAgent`
- a LangGraph `SupervisorAgent`
- real RAG retrieval from PostgreSQL + pgvector
- real CSV reading/filtering/aggregation
- a placeholder SQL worker path for orchestration demonstration
- YAML/Jinja prompts for source routing, intent detection, filter extraction, and final answer synthesis
- a command-line interface for loading documents and testing the graph

## Architecture

```text
User query
  -> Supervisor preprocess
       -> detect intent
       -> extract filters
       -> select wrapped DataReader worker
  -> DataReader graph
       -> parse query
       -> decide source: rag / csv / sql
       -> generate query
       -> execute selected source
       -> check result
       -> retry or fallback when needed
  -> Supervisor postprocess
       -> synthesize final answer with LLM
```

The top-level supervisor acts as the orchestrator. It owns the shared state, detects intent, extracts filters, delegates to the wrapped L5 Data Reader worker, collects `worker_results`, and writes the final answer.

## Implemented Workers

| Source | Status | Description |
| --- | --- | --- |
| `rag` | Fully implemented | Searches loaded TXT/PDF/DOCX documents stored in PostgreSQL + pgvector. |
| `csv` | Fully implemented | Reads `sample_documents/invoices.csv`, previews rows, filters rows, counts rows, and calculates totals/averages. |
| `sql` | Placeholder | Demonstrates routing/fallback extension point for a future relational SQL worker. |

## Project Structure

```text
.
├── main_graph.py                  # LangGraph CLI for Homework 3
├── graph_agent/
│   ├── state.py                   # TypedDict state definitions and reducers
│   ├── data_reader.py             # Data Reader graph: parse/route/execute/retry/fallback
│   └── supervisor.py              # Supervisor graph: preprocess/delegate/postprocess
├── prompts/
│   ├── intent_detector.yaml       # LLM intent classification
│   ├── filter_extractor.yaml      # LLM structured filter extraction
│   ├── source_classifier.yaml     # LLM source routing: rag/csv/sql
│   ├── supervisor_response.yaml   # Final answer synthesis
│   └── registry.py                # YAML + Jinja prompt renderer
├── rag/
│   ├── database.py                # SQLAlchemy engine/session helpers
│   ├── models.py                  # Document and DocumentChunk models
│   ├── repositories.py            # Repository pattern and pgvector search
│   ├── loaders.py                 # TXT/PDF/DOCX loaders
│   ├── chunker.py                 # Text chunking with overlap
│   ├── embeddings.py              # sentence-transformers embeddings
│   ├── pipeline.py                # load -> chunk -> embed -> store
│   └── service.py                 # RAG context retrieval service
├── sample_documents/
│   ├── contract_alpha.txt
│   ├── contract_gamma.txt
│   ├── invoice_beta.txt
│   ├── policy_remote_work.txt
│   ├── Security_Policy_Omega.pdf
│   ├── Supplier_Contract_Delta.docx
│   └── invoices.csv               # CSV worker test file
├── alembic/
│   └── versions/
│       └── 0001_create_rag_tables.py
├── docker-compose.yml             # PostgreSQL + pgvector
├── scripts/dev.sh                 # uv sync + Docker startup + LangGraph CLI
├── logs/                          # Manual test logs
├── .env.example
└── README.md
```

Legacy Homework 1 files such as `agent.py`, `main.py`, and `tools/` are still present because the LangGraph implementation reuses the existing LLM provider adapter and RAG/tooling foundation. The main entry point for this homework is `main_graph.py`.

## Setup

This project targets Python 3.12+.

Install dependencies:

```bash
uv sync
```

Create a local environment file:

```bash
cp .env.example .env
```

Configure the LLM provider:

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=YOUR_OPENAI_API_KEY
OPENAI_MODEL=gpt-5-nano-2025-08-07
```

The project also keeps the previous LiteLLM provider path available for local model experiments, but OpenAI was used for the most reliable JSON output during LangGraph testing.

## Database

Start PostgreSQL with pgvector:

```bash
docker compose up -d
```

Apply migrations:

```bash
.venv/bin/alembic upgrade head
```

Default local database connection:

```text
Host: localhost
Port: 5438
Database: rag_db
User: rag_user
Password: rag_password
```

The migration creates:

- `vector` extension
- `documents`
- `document_chunks`
- index on `document_id`
- HNSW vector index for cosine similarity search

## Running

Recommended:

```bash
./scripts/dev.sh
```

Manual run:

```bash
uv run python main_graph.py
```

or:

```bash
.venv/bin/python main_graph.py
```

## CLI Commands

```text
/load all                  Load all TXT/PDF/DOCX sample documents into pgvector
/load invoice_beta.txt     Load one sample document by name
/load path/to/file.pdf     Load one document by path
/history                   Show in-memory conversation history
/clear                     Clear conversation memory
/exit                      Quit
/quit                      Quit
```

CSV files are not loaded into pgvector. The CSV worker reads `sample_documents/invoices.csv` directly.

## Example Prompts

RAG document questions:

```text
What is the payment due date for invoice beta?
What happens if confidentiality is breached?
What is the termination notice in Contract Alpha?
How often is security training required?
What is the warranty period?
```

CSV worker questions:

```text
Show csv rows.
Show only rows where supplier is TechSoft Labs.
Count rows for Northwind Retail in the csv.
In the csv, what is the total amount for supplier TechSoft Labs?
What is the average total amount for CloudWorks SRL?
```

Conversation memory example:

```text
What is the payment due date for invoice beta?
What is the total amount for that invoice?
```

The second question uses the previous turn to resolve `that invoice` as `invoice beta`.

## Observability

Each LLM step prints model usage and timing:

```text
LLM intent detector used. model=gpt-5-nano-2025-08-07
Token usage: prompt=310, completion=82, total=392, latency=2.56s, speed=32.01 tok/s
```

The CLI also prints the final graph state summary:

```text
Supervisor graph result
Status: success
Intent: aggregate
Selected worker: data_reader
Selected workers: ['data_reader']
Filters: {'source_hint': 'csv', 'supplier': 'TechSoft Labs', 'metric': 'total'}
Worker results:
Messages:
Final answer: Total amount for TechSoft Labs in the CSV: 5500.0 RON.
```

The `logs/` folder contains manual traces from development and testing.

## LangGraph Concepts Demonstrated

- Typed graph state with `TypedDict`
- Reducers for accumulated fields:
  - `selected_workers`
  - `worker_results`
  - `messages`
- Node-based graph execution
- Conditional edges
- Retry and fallback flow
- Supervisor/orchestrator pattern
- Shared state between supervisor and worker
- LLM-based intent detection
- LLM-based filter extraction
- LLM-based source classification
- LLM-based final answer synthesis
- Simple in-memory conversation history passed into graph state

## Limitations

- Conversation memory is in-memory only and resets when the CLI exits.
- The SQL path is a placeholder worker and does not execute real SQL queries yet.
- The RAG pipeline skips duplicate documents by filename.
- Chunking is character-based, so a chunk can start mid-word.
- The CSV worker is intentionally simple and uses Python's standard `csv` module rather than Pandas.
- This project uses a manual provider adapter from the previous homework instead of LangChain chat model wrappers.

## Notes

The implementation intentionally keeps the graph mechanics visible for learning purposes. The goal is not to hide orchestration behind high-level abstractions, but to show how typed state, graph nodes, routing, worker results, and postprocessing fit together in a LangGraph agent.
