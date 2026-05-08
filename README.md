# OpenAI Chat CLI (Python)

Educational command-line agent project using the OpenAI Responses API with streamed output.
The focus is readability, modular design, and clear extension points.

## Features

- Streaming assistant responses in real time
- Multi-turn chat via `previous_response_id`
- YAML-defined agent profiles under `configs/agents/*.yaml`
- YAML-defined memory strategy profiles under `configs/memory/*.yaml`
- Agent-aware system prompt enforcement (role, behavior, capabilities)
- Asynchronous memory derivation after each assistant response
- Memory injection with strategy + token budget controls
- Filesystem memory persistence as YAML entries in `state/memory/`
- Qdrant vector ingestion and cleanup commands
- Embedding similarity test command
- Document RAG ingestion from local files and URLs
- Chat-time RAG retrieval on every user message with source injection
- MCP tool integration via HTTP-configured servers
- Dedicated HTTP MCP server for `document_*` tools
- Agent runtime polling process for persisted jobs (`state/jobs/{id}.json`)
- Task processor with LLM-driven `validate -> plan -> work` execution
- Slash commands to control chat flow and active agent
- Secrets loaded from `.env`

## Project Structure (Learning-Oriented)

- `src/agent/cli.py`: command parsing and CLI command dispatch.
- `src/agent/main.py`: interactive chat loop and slash-command handling.
- `src/agent/chat_bootstrap.py`: chat runtime initialization and validation.
- `src/agent/app_context.py`: shared env parsing and client/tool runtime factories.
- `src/agent/runtime_processors.py`: runtime processor implementations (`echo`, `task_step`).
- `src/agent/mcp_*`: MCP config loading, protocol client, and tool port adapter.
- `src/agent/memory_*`: memory config, storage, derivation, and injection runtime.
- `src/agent/rag_*` and `rag_ingestion.py`: RAG chunking, ingestion, retrieval, and reranking.

## Agent Configuration

Each agent is a YAML file at:

`configs/agents/{agent}.yaml`

Required fields:

- `identifier` (string)
- `role` (string)
- `behavior` (string)
- `capabilities` (list of strings)
- `memory_types` (list of memory type identifiers from `configs/memory/*.yaml`)
- `tool_policy` (list of tool names/prefixes, e.g. `get_datetime`, `mcp_documents_document_`)
  You can also enable `schedule` and `task_` tools to enqueue runtime jobs from chat.

Included examples:

- `configs/agents/personal_assistant.yaml`
- `configs/agents/loyalty_program_manager.yaml`

## MCP Integration Configuration

MCP servers are configured in:

`configs/integrations/mcp.yaml`

This project currently supports HTTP MCP servers.

Example:

```yaml
servers:
  local_example:
    enabled: true
    url: "http://127.0.0.1:7001"
    tool_prefix: "mcp_local_"
    include_tools: []
    exclude_tools: []
    auth_headers:
      Authorization: "Bearer ${MCP_TOKEN}"
      X-API-Key: "${MCP_API_KEY:-optional-default}"
    timeout_seconds: 30.0
    protocol_version: "2025-06-18"
```

Discovered MCP tools are merged with builtin tools and can be enabled for an agent through `tool_policy` by full name or prefix (for example `mcp_local_`).
Configured `auth_headers` are attached to MCP requests via `params._meta.headers`.
Header values support environment expansion with `${VAR}` and `${VAR:-default}`.

The repository includes a dedicated `documents` MCP integration entry:

- URL: `http://127.0.0.1:7001/mcp`
- Prefix: `mcp_documents_`
- Tools: `document_create`, `document_read`, `document_update`, `document_list`

## Memory Configuration

Each memory type is a YAML file at:

`configs/memory/{memory}.yaml`

Required fields:

- `identifier` (string)
- `derivation.model` (string, recommended small model like `gpt-5-nano`)
- `derivation.max_messages` (positive int)
- `derivation.score_threshold` (float, `0.0` to `1.0`)
- `derivation.inject_previous_memory` (bool)
- `derivation.previous_memory_last_n` (positive int)
- `derivation.prompt` (string)
- `injection.strategy` (`last_n` or `rag`)
- `injection.token_budget` (positive int)
- if `injection.strategy=last_n`: `injection.last_n` (positive int)
- if `injection.strategy=rag`: `injection.top_k` (positive int)

Included examples:

- `configs/memory/user_profile.yaml`
- `configs/memory/task_context.yaml`

Derived entries are persisted as one file per memory entry:

- `state/memory/{name}.yaml`

Each file includes `agent_id`, and memory is injected only for the currently selected agent.
Each file also includes a `relevance` score (`0.0` to `1.0`) for the memory entry.

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

3. Create `.env` from the template:

```bash
cp .env.example .env
```

4. Configure `.env`:

```dotenv
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-5
OPENAI_AGENT=personal_assistant
```

## Run

Show command help (default when no command is provided):

```bash
PYTHONPATH=src python3 -m agent.cli
```

Start chat loop:

```bash
PYTHONPATH=src python3 -m agent.cli chat
```

Run dedicated documents MCP server (HTTP):

```bash
PYTHONPATH=src python3 -m agent.cli serve-documents-mcp
```

Optional:

```bash
PYTHONPATH=src python3 -m agent.cli serve-documents-mcp --host 127.0.0.1 --port 7001 --path /mcp
```

Run agent runtime polling process:

```bash
PYTHONPATH=src python3 -m agent.cli run-agent-runtime
```

Run a single cycle and exit:

```bash
PYTHONPATH=src python3 -m agent.cli run-agent-runtime --once
```

Task tools available in chat:

- `task_create(objective)`
- `task_get(task_id)`
- `task_list()`
- `task_schedule(task_id)` schedules only the first task invocation (`validate` step)
- `schedule(job_type, arguments?)` for generic job enqueue

Or install as a script and run:

```bash
python3 -m pip install -e .
openai-chat chat
```

## Docker Compose (Qdrant)

Start Qdrant:

```bash
docker compose up -d qdrant
```

Qdrant is exposed on `http://localhost:7333`.

## Vector Commands

Ingest existing memory files from `state/memory/*.yaml` into Qdrant:

```bash
PYTHONPATH=src python3 -m agent.cli ingest-memory
```

Clear the configured Qdrant collection:

```bash
PYTHONPATH=src python3 -m agent.cli clear-vectors
```

Test embedding similarity against 10 baked random fact strings:

```bash
PYTHONPATH=src python3 -m agent.cli test-embeddings "your input text"
```

Interactively compare two user inputs (keyboard input), print both vectors, and cosine similarity:

```bash
PYTHONPATH=src python3 -m agent.cli compare-embeddings
```

Ingest documents for RAG from local files and/or URLs:

```bash
PYTHONPATH=src python3 -m agent.cli ingest-rag-documents ./notes.txt https://example.com/file.pdf
```

Embed/upsert previously chunked files in batches:

```bash
PYTHONPATH=src python3 -m agent.cli embed-rag-chunks --batch-size 64
```

Embed only specific sources by hash or chunk file path:

```bash
PYTHONPATH=src python3 -m agent.cli embed-rag-chunks cf1800f0... ./storage/rag/abc_chunked.json
```

Tune parallelism:

```bash
PYTHONPATH=src python3 -m agent.cli ingest-rag-documents ./docs/*.pdf --workers 4 --pdf-fact-workers 6
```

Supported source types:

- text
- csv
- pdf
- images

RAG ingestion storage layout:

- raw file: `storage/rag/{sha256_hash}.{ext}`
- metadata: `storage/rag/{sha256_hash}_metadata.json`
- chunk file: `storage/rag/{sha256_hash}_chunked.json`

The metadata file includes fields such as:

- `loaded_at`
- `ingested_at`
- `uri`
- `canonical_uri`
- `media_type`
- `hash`

For PDFs, each page is rendered and processed. Tables and images are sent to the LLM to extract facts.
For CSV (table-like) and image sources, LLM-assisted fact extraction is also applied.
After chunking, run `embed-rag-chunks` to embed and upsert in batches.

Metadata stored per ingested vector includes:

- `ingestion_date`
- `source_of_information`
- `memory_type`
- `agent_id`
- plus original memory text/relevance/timestamp fields

## Environment

Optional vector command settings:

- `OPENAI_EMBEDDING_MODEL` (default: `text-embedding-3-small`)
- `QDRANT_URL` (default: `http://localhost:7333`)
- `QDRANT_API_KEY` (optional)
- `QDRANT_COLLECTION` (default: `agent_memory`)
- `QDRANT_RAG_COLLECTION` (default: `rag_documents`)
- `MEMORY_SOURCE_OF_INFORMATION` (default: `derived_memory`)
- `OPENAI_RAG_EXTRACTION_MODEL` (default: `gpt-5`)
- `RAG_INGEST_WORKERS` (default: `2`)
- `RAG_PDF_FACT_WORKERS` (default: `4`)
- `RAG_EMBED_BATCH_SIZE` (default: `64`)
- `RAG_CHAT_TOP_K` (default: `4`)
- `RAG_CHAT_FETCH_K` (default: `12`)
- `RAG_CHAT_SCORE_THRESHOLD` (default: `0.4`)

## Slash Commands

- `/help` show commands
- `/exit`, `/quit`, or `/interrupt` exit app
- `/new` reset conversation thread
- `/agents` list available agents
- `/agent` show current agent
- `/agent <identifier>` select active agent and reset thread
- `/model` show current model
- `/model <name>` set model
- `/tools` list all tools and mark those available to current agent
- `/memory` show current memory injection snapshot
- `/memory clear` clear derived memory entries
- `/system` show extra system instructions
- `/system clear` clear extra system instructions
- `/system <text>` set extra system instructions

## Notes

- Press `Ctrl+C` while streaming to stop the current response.
- On each user message, chat performs RAG retrieval from `QDRANT_RAG_COLLECTION`.
- Retrieved snippets are reranked by a simple reranker stub and injected into the system prompt with source labels.
- Agent role/behavior/capabilities are injected into every request's system instructions.
- Out-of-scope requests are expected to be declined according to the active agent profile.
- Memory derivation runs asynchronously and does not block the prompt loop.
- Derived memory is scoped per agent and persisted to `state/memory/*.yaml`.
- Derived entries are stored only when `relevance >= derivation.score_threshold`.
- When `derivation.inject_previous_memory` is true, recent persisted memory is injected during derivation to produce only new or updated entries.
- Only memory kinds listed in each agent's `memory_types` are derived and injected for that agent.
- For `rag` injection, the user message is embedded and queried in Qdrant with strict filters:
  `memory_type=<current type>` and `agent_id=<active agent>`, with `score_threshold=0.4`.
- RAG results are reranked by final score:
  `0.7 * user_input_match + 0.3 * memory_item_relevance`.
- Builtin tools are routed via a tool port and include:
  `get_datetime`, `fetch_website`, `schedule`.
- `document_*` tools are exposed via the dedicated documents MCP server with prefix `mcp_documents_`.
- Documents are stored under `storage/documents`.
- Scheduled jobs are stored under `state/jobs/{id}.json` and include state transitions:
  `queued` -> `running` -> `succeeded` or `failed`.
- Initial processor set includes `echo` job type, which prints a runtime log line.
- Task state is persisted under `state/tasks/{id}.json`.
- `task_step` processor executes LLM-backed structured steps:
  `validate` (objective clarity), `plan` (execution plan), `work` (objective execution using tools including MCP).
- The processor self-schedules the next task step as a new job to persist each transition between steps.

## License

MIT (see [LICENSE](./LICENSE)).
