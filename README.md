# SkillLab LangGraph Agent: Memory, Caching & Intent Classifier

Homework project for the SkillLab AI Agent Development course.

This version extends the LangGraph Data Reader / Supervisor agent with the
Homework 4 optimization layer:

- persistent conversation memory stored in PostgreSQL
- Anthropic prompt caching with latency/token measurements
- a `scikit-learn` intent classifier trained with `TF-IDF + LogisticRegression`
- comparison between the deterministic classifier and the LLM classifier

The project still includes the previous RAG and multi-agent orchestration work:
a Supervisor graph, a Data Reader worker, RAG retrieval over documents, CSV
analysis, shared state, retry/fallback behavior, and YAML/Jinja prompts.

## Assignment Scope

Homework 4 asks for three connected improvements:

1. **Conversation Memory (L8)**
   - Add conversation memory to the agent.
   - Integrate memory in the LangGraph flow.
   - Persist memory in PostgreSQL for long-term storage.

2. **Prompt Caching (L8)**
   - Use Anthropic prompt caching with `cache_control: ephemeral`.
   - Cache stable context such as system prompts and repeated fixed context.
   - Measure latency and token behavior.

3. **Intent Classifier with scikit-learn (L7)**
   - Train a text classifier with `TF-IDF + LogisticRegression`.
   - Use training data with `query + label`.
   - Compare latency, token cost, and accuracy between the classifier and the
     LLM intent detector.

## What Is Implemented

- LangGraph `SupervisorAgent` with typed shared state.
- Wrapped `DataReaderAgent` worker.
- Persistent hybrid memory:
  - recent conversation window
  - rolling LLM-generated summary
  - PostgreSQL persistence
- Anthropic provider using Claude Haiku 4.5:
  - `claude-haiku-4-5-20251001`
  - prompt caching support
  - cache creation/read token reporting
- RAG over TXT/PDF/DOCX documents:
  - PostgreSQL + pgvector
  - sentence-transformers embeddings
  - cosine similarity search
- CSV worker:
  - reads `sample_documents/invoices.csv`
  - filters rows
  - counts rows
  - calculates totals and averages
- SQL worker placeholder for future extension.
- Intent classifier:
  - training data: `classifier/data/intent_training.csv`
  - eval data: `classifier/data/intent_eval.csv`
  - trained model: `models/intent_classifier.joblib`
  - hybrid routing: sklearn first, LLM fallback when confidence is low
- Observability:
  - token usage
  - latency
  - tokens per second
  - cache creation/read metrics
  - classifier comparison logs

## Architecture

```text
User query
  -> main_graph.py
       -> load persistent memory from PostgreSQL
       -> invoke Supervisor graph

Supervisor graph
  -> preprocess
       -> sklearn intent classifier
       -> LLM fallback intent detector when needed
       -> LLM filter extraction
  -> memory_check
       -> answer from conversation memory when possible
       -> otherwise route to worker
  -> data_reader worker
       -> decide source: rag / csv / sql
       -> execute selected source
       -> retry/fallback if needed
  -> postprocess
       -> synthesize final answer with LLM
  -> save user/assistant turn to persistent memory
       -> summarize older messages when threshold is reached
```

## Project Structure

```text
.
├── main_graph.py                         # Main LangGraph CLI
├── graph_agent/
│   ├── state.py                          # TypedDict state definitions/reducers
│   ├── data_reader.py                    # Data Reader graph
│   └── supervisor.py                     # Supervisor graph + memory/classifier routing
├── memory/
│   ├── models.py                         # memory_sessions and chat_messages models
│   ├── repositories.py                   # Persistent memory repository
│   └── manager.py                        # Summary + window memory manager
├── classifier/
│   ├── data/
│   │   ├── intent_training.csv           # query + label training data
│   │   └── intent_eval.csv               # held-out eval data
│   ├── intent_classifier.py              # sklearn model loader/predictor
│   ├── train_intent_classifier.py        # TF-IDF + LogisticRegression trainer
│   └── compare_intent_classifiers.py     # sklearn vs LLM comparison script
├── models/
│   └── intent_classifier.joblib          # trained sklearn classifier
├── prompts/
│   ├── intent_detector.yaml              # LLM intent detection
│   ├── filter_extractor.yaml             # LLM filter extraction
│   ├── source_classifier.yaml            # RAG/CSV/SQL routing
│   ├── graph_memory_answer.yaml          # decide if memory can answer
│   ├── graph_conversational_agent.yaml   # conversational responses
│   ├── memory_summary.yaml               # rolling memory summary
│   ├── supervisor_response.yaml          # final answer synthesis
│   └── registry.py                       # YAML + Jinja prompt renderer
├── rag/
│   ├── database.py                       # SQLAlchemy engine/session helpers
│   ├── models.py                         # Document and DocumentChunk models
│   ├── repositories.py                   # repository pattern + pgvector search
│   ├── loaders.py                        # TXT/PDF/DOCX loaders
│   ├── chunker.py                        # text chunking
│   ├── embeddings.py                     # sentence-transformers embeddings
│   ├── pipeline.py                       # load -> chunk -> embed -> store
│   └── service.py                        # RAG retrieval service
├── sample_documents/
│   ├── contract_alpha.txt
│   ├── contract_gamma.txt
│   ├── invoice_beta.txt
│   ├── policy_remote_work.txt
│   ├── Security_Policy_Omega.pdf
│   ├── Supplier_Contract_Delta.docx
│   └── invoices.csv
├── alembic/                              # database migrations
├── docker-compose.yml                    # PostgreSQL + pgvector
├── scripts/dev.sh                        # uv sync + Docker startup + CLI
├── logs/
│   ├── cache_test_latency.md             # Anthropic prompt caching experiment
│   └── intent_classifier_comparison.md   # sklearn vs LLM comparison
├── .env.example
└── README.md
```

Legacy files from earlier homework stages, such as `agent.py`, `main.py`, and
`tools/`, are intentionally still present. The Homework 4 entry point is
`main_graph.py`.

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

Configure the LLM provider. For Homework 4, Anthropic was used because the
assignment requires prompt caching:

```env
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=YOUR_ANTHROPIC_API_KEY
ANTHROPIC_MODEL=claude-haiku-4-5-20251001
ANTHROPIC_PROMPT_CACHE=true
```

OpenAI and LiteLLM providers are still available from previous homework stages:

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=YOUR_OPENAI_API_KEY
OPENAI_MODEL=gpt-5-nano-2025-08-07
```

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

The migrations create:

- `vector` extension
- RAG tables:
  - `documents`
  - `document_chunks`
  - HNSW vector index for cosine similarity search
- Memory tables:
  - `memory_sessions`
  - `chat_messages`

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
/history                   Show persistent memory summary and recent messages
/clear                     Clear persistent memory for the active session
/exit                      Quit
/quit                      Quit
```

CSV files are not loaded into pgvector. The CSV worker reads
`sample_documents/invoices.csv` directly.

## Conversation Memory

The memory implementation uses a hybrid strategy:

- A recent message window keeps the latest turns available in full.
- Older messages are periodically summarized by an LLM.
- The rolling summary and raw chat messages are persisted in PostgreSQL.

This allows the agent to remember user facts and previous answers across turns
without sending the entire conversation forever.

Example behavior:

```text
You: Hello my name is Matei and I am working on homework 4.
...
You: Do you remember my name?
Final answer: Yes, your name is Matei.
```

The Supervisor also checks whether the current question can be answered from
conversation memory before calling the Data Reader worker. For example,
follow-up questions like “what was the penalty again?” can be answered from
memory instead of running RAG again.

## Prompt Caching

The Anthropic provider supports prompt caching by sending:

```json
{
  "cache_control": {
    "type": "ephemeral"
  }
}
```

The experiment in [logs/cache_test_latency.md](logs/cache_test_latency.md)
confirmed that caching was active for Claude Haiku 4.5.

Measured result:

```text
first request: cache_creation=5116, latency=2.12s
second request: cache_read=5116, latency=0.87s
third request: cache_read=5116, latency=0.80s
```

Observed improvement:

```text
2.12s -> 0.87s  (~59% faster)
2.12s -> 0.80s  (~62% faster)
```

This demonstrates that repeated stable context can be cached and reused instead
of being processed as fresh input on every request.

## Intent Classifier

The Homework 4 intent classifier is implemented with:

- `TfidfVectorizer`
- `LogisticRegression`
- labels: `search`, `extract`, `summarize`

Training data:

```text
classifier/data/intent_training.csv
```

Evaluation data:

```text
classifier/data/intent_eval.csv
```

Trained model:

```text
models/intent_classifier.joblib
```

Train the model:

```bash
.venv/bin/python -m classifier.train_intent_classifier \
  --data classifier/data/intent_training.csv \
  --output models/intent_classifier.joblib
```

The Supervisor uses a hybrid routing strategy:

1. Try the sklearn classifier first.
2. If confidence is high enough, use that result.
3. If confidence is low, fall back to the LLM intent detector.

The threshold is configurable:

```env
INTENT_CLASSIFIER_MODEL_PATH=models/intent_classifier.joblib
INTENT_CLASSIFIER_MIN_CONFIDENCE=0.50
```

## Classifier Comparison

The comparison script measures latency, token usage, and prediction accuracy:

```bash
.venv/bin/python -m classifier.compare_intent_classifiers \
  --data classifier/data/intent_eval.csv
```

The saved result is in
[logs/intent_classifier_comparison.md](logs/intent_classifier_comparison.md).

Measured result:

```text
sklearn TF-IDF + LogisticRegression
- accuracy: 0.97
- average latency: 0.0025s
- average confidence: 0.53
- confidence threshold: 0.50
- confident predictions: 16
- LLM fallback predictions: 14
- confident-only accuracy: 1.00
- token cost: 0

LLM classifier
- accuracy: 0.80
- average latency: 1.2392s
- prompt tokens: 14488
- completion tokens: 549
- total tokens: 15037
```

Conclusion: for this project-specific dataset, the sklearn classifier is much
faster and has no token cost. The LLM fallback remains useful for uncertain
queries.

## Example Prompts

Conversation memory:

```text
Hello my name is Matei and I am working on homework 4.
Do you remember my name?
```

RAG document questions:

```text
What is the payment due date for invoice beta?
What happens if confidentiality is breached?
What is the termination notice in Contract Alpha?
What is the dispute language agreement for the gamma contract?
```

CSV worker questions:

```text
Show csv rows.
Show only rows where supplier is TechSoft Labs.
What is the price for the invoice from DesignForge Agency?
What is the total amount for supplier TechSoft Labs?
```

Summary/extraction questions:

```text
Summarize Contract Alpha.
Extract the supplier and client from invoice beta.
Give me JSON for the DesignForge invoice row.
```

## Observability

The CLI prints useful debugging information:

```text
LLM intent detector used. model=claude-haiku-4-5-20251001
Token usage: prompt=810, completion=19, total=829, latency=1.44s, speed=13.16 tok/s
```

For classifier routing:

```text
sklearn intent classifier used. label=summarize, confidence=54.4%
sklearn intent classifier selected: summarize
```

For memory shortcuts:

```text
LLM memory answer checker selected memory answer.
Supervisor answered from conversation memory.
```

For prompt caching:

```text
Token usage: prompt=3, completion=13, total=5132, cache_read=5116
```

## Concepts Demonstrated

- LangGraph typed state
- LangGraph nodes and conditional edges
- Supervisor/orchestrator pattern
- Shared state between supervisor and worker
- Retry and fallback flow
- RAG retrieval with pgvector
- CSV analysis worker
- Persistent PostgreSQL conversation memory
- Hybrid memory: summary + recent message window
- Anthropic prompt caching
- Token/latency observability
- sklearn intent classification
- Hybrid classifier routing with LLM fallback
- YAML/Jinja prompt management

