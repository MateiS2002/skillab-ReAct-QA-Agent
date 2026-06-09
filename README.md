# SkillLab ReAct QA Agent + RAG Document Analyst

Homework project for the SkillLab AI Agent Development course. The project started as a manual ReAct-style QA agent and was extended with a RAG document analyst pipeline using PostgreSQL + pgvector.

The implementation intentionally keeps the core mechanics explicit instead of hiding them behind LangChain:

- Pydantic tool schemas
- YAML/Jinja prompts
- provider adapters
- manual ReAct loop
- document loading/chunking/embedding
- pgvector similarity search
- agent tool integration

![CLI demo](cli-test.png)

## What This Project Does

This is an interactive command-line AI agent that can answer normal questions, remember the current chat session, call Python tools, and answer questions from locally loaded documents.

The agent follows a ReAct flow:

```text
User request -> LLM decides next action -> Python tool runs -> observation returns to LLM -> final answer
```

For RAG document questions, the flow is:

```text
Document -> load -> chunk -> embed -> store in pgvector
Question -> embed -> similarity search -> retrieved context -> final answer
```

## Features

- manual ReAct loop with single and multi-tool calls
- in-memory conversation history
- separate per-question scratchpad
- YAML/Jinja prompt registry
- Pydantic validation for tool parameters
- OpenAI and LiteLLM provider switching
- token usage, latency, and tokens/second logging
- verbose trace mode for debugging tool use
- code-level guardrails for required tools
- document ingestion pipeline for TXT/PDF/DOCX
- sentence-transformers embeddings
- PostgreSQL + pgvector storage
- Alembic migrations
- RAG search tool connected to the existing agent
- `/load` CLI command for ingesting test documents

## Project Structure

```text
.
├── agent.py                    # Provider adapters, ReAct loop, guardrails, token logging
├── main.py                     # Interactive CLI and /load command
├── docker-compose.yml          # PostgreSQL + pgvector
├── alembic.ini                 # Alembic configuration
├── alembic/
│   ├── env.py                  # Migration environment wired to rag.database
│   └── versions/
│       └── 0001_create_rag_tables.py
├── rag/
│   ├── database.py             # SQLAlchemy engine, session, transaction manager
│   ├── models.py               # Document and DocumentChunk models
│   ├── repositories.py         # Repository pattern for documents/chunks/search
│   ├── loaders.py              # TXT/PDF/DOCX loading
│   ├── chunker.py              # Text splitting with overlap
│   ├── embeddings.py           # sentence-transformers embedding helpers
│   ├── pipeline.py             # load -> chunk -> embed -> store
│   ├── service.py              # RAGService search/context formatting
│   └── schemas.py              # Pydantic document pipeline schemas
├── tools/
│   ├── params_models.py        # Pydantic schemas for tool inputs
│   ├── registry.py             # TOOL_REGISTRY and @register_tool decorator
│   ├── tool_wrapper.py         # Safe tool validation/execution/catalog
│   └── basic_tools.py          # Calculator, date/time, news, page, RAG tools
├── prompts/
│   ├── registry.py             # YAML loader and Jinja renderer
│   ├── extract.yaml
│   ├── planner.yaml
│   ├── analyst.yaml
│   └── summary.yaml
├── sample_documents/           # Synthetic RAG test documents
├── logs/                       # Saved CLI traces from manual test runs
├── scripts/
│   └── dev.sh                  # uv sync + Docker startup + CLI launcher
├── cli-test.png
├── .env.example
└── README.md
```

## Available Tools

| Tool | Purpose |
| --- | --- |
| `calculator` | Evaluates simple arithmetic expressions after input validation. |
| `get_date` | Returns the current date or an offset date in `DD-MM-YYYY` format. |
| `get_time` | Returns the current local time in `HH:MM` or `HH:MM:SS` format. |
| `get_latest_news` | Reads Google News RSS headlines for a location/topic. |
| `get_page` | Fetches an accessible HTML page and extracts readable text. |
| `search_documents` | Searches loaded local documents with pgvector and returns relevant chunks with sources. |

The news tools are intentionally honest about retrieval boundaries: RSS results are treated as headlines/snippets, not full article content. Full-page summaries are only based on `get_page` observations.

## Setup

This project targets Python 3.12+.

### Using `uv`

Install dependencies:

```bash
uv sync
```

Create a local `.env` file:

```bash
cp .env.example .env
```

Configure one provider.

### OpenAI Provider

Recommended for the most consistent strict JSON and tool-call behavior:

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=YOUR_OPENAI_API_KEY
OPENAI_MODEL=gpt-5-nano-2025-08-07
```

During development, using the nano model was very inexpensive for this CLI workflow: roughly 300,000 tokens used cost about $0.04 in my testing.

### LiteLLM Provider

Useful for local experimentation with Ollama-backed models:

```env
LLM_PROVIDER=litellm
LITELLM_URL=http://localhost:4000/chat/completions
LITELLM_MODEL=gemma
```

Local models can work, but smaller/quantized models may be less consistent with strict JSON and tool-call formatting.

### Provider Extensibility

The LLM layer uses a small factory/adapter pattern, so additional providers can be added by implementing another `LLMClient`. A Google Gemini adapter would fit naturally in this structure, but it is intentionally not included because I did not have a Google API key available for testing.

## Database Setup

Start PostgreSQL with pgvector:

```bash
docker compose up -d
```

Apply migrations:

```bash
.venv/bin/alembic upgrade head
```

The default local database URL is:

```text
postgresql+psycopg://rag_user:rag_password@localhost:5438/rag_db
```

IntelliJ/DataGrip connection:

```text
Host: localhost
Port: 5438
Database: rag_db
User: rag_user
Password: rag_password
```

The first migration creates:

- `vector` extension
- `documents`
- `document_chunks`
- normal index on `document_id`
- HNSW index on `embedding vector_cosine_ops`

## Dev Script

For convenience, use:

```bash
./scripts/dev.sh
```

It runs:

```text
uv sync
source .venv/bin/activate
docker compose up -d
python main.py
```

This keeps infrastructure startup outside the Python application while still making local development easy.

## Running The Agent

Manual run:

```bash
python main.py
```

Or with `uv`:

```bash
uv run python main.py
```

CLI commands:

```text
/verbose on              Show ReAct trace and tool calls
/verbose off             Hide ReAct trace
/history                 Print current in-memory conversation history
/clear                   Clear conversation history
/load all                Load all .txt files from sample_documents/
/load contract_alpha.txt Load one sample document by name
/load path/to/file.pdf   Load a TXT/PDF/DOCX by path
/exit                    Quit
/quit                    Quit
```

## RAG Test Documents

The `sample_documents/` folder contains synthetic documents for deterministic testing:

- `contract_alpha.txt`
- `contract_gamma.txt`
- `invoice_beta.txt`
- `policy_remote_work.txt`

Example RAG prompts:

```text
What is the payment due date for invoice beta?
What happens if confidentiality is breached?
How often is security training required?
What is the warranty period?
Where are confidentiality disputes resolved?
```

Example multi-tool prompt:

```text
What is a 10 percent discount from the total amount in invoice beta?
```

Expected flow:

```text
search_documents -> calculator -> final answer
```

## Logs

The `logs/` folder stores manual CLI traces from development and testing. These logs are useful for showing:

- whether a tool was actually called
- retrieved RAG chunks and similarity scores
- rejected final answers and self-correction
- token usage, latency, and tokens/second
- multi-step flows such as RAG retrieval followed by calculator use

They are not required at runtime, but they are helpful evidence for the homework/demo process.

## ReAct And Memory Design

The project separates two memory concepts:

- **Conversation history**: previous user/assistant turns from the current CLI session.
- **ReAct scratchpad**: temporary tool calls, observations, corrections, and retries for the current user request.

This avoids polluting long-term chat memory with large raw tool outputs while still allowing each question to complete a multi-step reasoning loop.

The document database is persistent. The agent is prompted to call `search_documents` for document-domain questions even if the current chat session did not run `/load`.

## Guardrails

The agent uses prompt rules plus code-level guardrails. If the model tries to finalize before using a required tool, the loop adds a correction to the scratchpad and gives the model another iteration.

Current enforced cases:

- arithmetic expressions require `calculator`
- discounts, percentages, totals, amounts, prices, costs, and penalties with numbers require `calculator`
- document-domain questions require `search_documents`
- document-derived calculations require `search_documents` before `calculator`
- current date/day requests require `get_date`
- current time requests require `get_time`
- URL-reading requests require `get_page`
- malformed JSON responses trigger a format-repair iteration

This is visible in verbose mode as additional iterations before the final answer.

## Observability

Every model response logs token usage and request timing:

```text
Token usage: prompt=2303, completion=588, total=2891, latency=5.68s, speed=103.50 tok/s
```

Verbose mode additionally prints:

```text
Iteration 1
LLM response: ...
Calling tool: search_documents
Tool args: ...
Observation: ...
```

## Notes For The SkillLab Assignment

Homework 1 focused on implementing a manual ReAct QA agent with tools and prompts.

Homework 2 extends it into a document analyst with RAG:

- loader registry for TXT/PDF/DOCX
- chunking with overlap
- Pydantic schemas for extraction/pipeline results
- sentence-transformers embeddings
- PostgreSQL + pgvector storage
- Alembic migration
- repository pattern
- similarity search with cosine distance
- `RAGService.search/get_context`
- `search_documents` tool connected to the existing ReAct agent

## Limitations

- Conversation history is in-memory only and resets when the CLI exits.
- The document database persists, but `/load` currently skips duplicates by filename.
- RAG chunking is character-based, so chunks may start mid-word; paragraph-aware chunking would improve retrieval quality.
- RSS news results are headline/snippet based; they are not full article reads.
- `get_page` is best-effort and can be blocked by Cloudflare, paywalls, or JavaScript-heavy sites.
- Token budgeting is observed after each API call, but the project does not yet trim or summarize long history.
- The calculator is intentionally simple and restricted to basic arithmetic characters.
