# Multi-Provider Enterprise RAG System

Retrieval-Augmented Generation backend with a unified API over multiple LLM providers, role-based access control, document versioning, and multi-agent workflows.

> Educational reference implementation: a study guide for building scalable AI systems.

---

## Features

- **Multi-provider RAG**: OpenAI GPT, Google Gemini, Hugging Face, CustomLLM, LlamaServer
- **Enterprise RBAC**: role hierarchy, sensitivity levels, department restrictions
- **Document versioning**: non-destructive updates with full version history
- **Persistent conversations**: SQLite-backed history
- **Hybrid retrieval**: BM25 + vector search with cross-encoder reranking
- **Paragraph-aware chunking**
- **Four agent orchestrators** (AutoGen, Custom, MCP, CrewAI) behind `/api/agents/query`
- **Multimodal**: speech-to-text, text-to-speech, OCR, emotion detection
- **JWT auth** (HS256) with audit logging
- **Prompt optimization**: token budgeting, context truncation, templates

---

## Architecture

```
HTTP Request
  → FastAPI router
  → JWT auth (optional)
  → RBAC check
  → Container (DI)
  → Service (RAG / Agent / CrewAI)
  → Response
```

### RAG providers

| Provider | Endpoint value | Type |
|----------|----------------|------|
| OpenAI GPT | `gpt`, `openai` | Cloud API |
| Google Gemini | `google` | Cloud API |
| Hugging Face | `huggingface`, `hf` | Cloud API |
| CustomLLM | `customllm` | Third-party API (preferred) |
| LlamaServer | `llamaserver` | Local OpenAI-compatible server |

### Agent orchestrators and workflows

| Orchestrator | `orchestrator_type` | Workflows |
|--------------|---------------------|-----------|
| AutoGen v0.4 | `autogen` | debate, research, smart_assistant, smart_travel_planner, prompt_evaluation |
| Custom (LLM loop) | `custom` | debate, research, smart_assistant, smart_travel_planner |
| MCP | `mcp` | smart_assistant |
| CrewAI | `crewai` | debate, research, smart_travel_planner, prompt_evaluation |

| Workflow | Agents |
|----------|--------|
| `debate` | Advocate, Critic, Moderator |
| `research` | Planner, Researcher, Verifier, Analyst, Evaluator, ReportWriter |
| `smart_assistant` | ToolSelector, ToolExecutor, Summarizer |
| `smart_travel_planner` | TravelToolSelector, ToolExecutor, TravelPlanner |
| `prompt_evaluation` | PromptParser, CriteriaJudge, Improver, EvalReporter |

---

## Quick Start

### Prerequisites

- Python 3.10+ (the Docker image uses 3.11)
- An API key for at least one cloud provider, or a running LlamaServer

### Installation

```bash
git clone https://github.com/developer-shubham101/ai_engineer.git
cd ai_engineer/ai_backend
pip install -r requirements.txt
cp .env.example .env                                # add your API keys
python ./scripts/download_embeddings_models.py      # download embedding models
python -m app.main
```

Optional extras: `requirements/requirements_agents.txt`, `requirements/requirements_mcp.txt`, `requirements/requirements_multimodal.txt`.

To use LlamaServer, start it before the app (see [Run Local LLM Server](documents/llm_cpp/run_local_llm_cpp.md)), then set `LLAMASERVER_BASE_URL` and `CREW_BASE_URL` in `.env`.

### First requests

```bash
# RAG query
curl -X POST "http://localhost:8000/api/rag/gpt/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the company policies?", "use_llm": true}'

# Agent query
curl -X POST "http://localhost:8000/api/agents/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Tesla stock price?", "orchestrator_type": "autogen", "workflow": "smart_assistant"}'
```

Interactive docs are at `http://localhost:8000/docs`.

---

## Configuration

Key variables in `.env` (see `.env.example` for the full list):

```bash
# Cloud providers
OPENAI_API_KEY=<your_openai_key>
GOOGLE_API_KEY=<your_google_key>
HUGGINGFACE_API_TOKEN=<your_hf_token>

# Custom / third-party LLM
CUSTOMLLM_BASE_URL=http://localhost:8080
CUSTOMLLM_API_KEY=<your_key>

# LlamaServer
LLAMASERVER_BASE_URL=http://127.0.0.1:8080/v1
LLAMASERVER_MODEL_NAME=mistral-7b-instruct-v0.2

# CrewAI (llama-server endpoint)
CREW_BASE_URL=http://localhost:8080

# Agent tools (optional)
OPENWEATHER_API_KEY=<your_key>   # real weather data
SERPAPI_KEY=<your_key>           # web_search via SerpAPI instead of DuckDuckGo

# Vector store and embeddings
VECTOR_STORE_TYPE=faiss          # faiss (default) or chroma
EMBEDDING_MODEL_KEY=bge-small-en-v1.5

# Auth
JWT_SECRET_KEY=<change-in-production>
JWT_EXPIRATION_DAYS=1

# Server
HOST=0.0.0.0
PORT=8000
DEBUG=false
```

---

## Security and RBAC

### Role hierarchy

```
SuperAdmin (4) → Manager (3) → HR (2) → Employee (1) → Guest (0)
```

`PublicUser` also sits at level 0.

### Sensitivity levels

| Level | Value | Access |
|-------|-------|--------|
| `super_confidential` | 4 | SuperAdmin only |
| `highly_confidential` | 3 | Manager+ |
| `role_confidential` | 2 | HR+ |
| `department_confidential` | 1 | Employee+ in the same department |
| `personal` | 1 | Owner + HR+ |
| `public_internal` | 0 | Everyone |

---

## API Reference

All routes are prefixed with `/api`.

### Authentication

```http
POST /api/auth/token            {"username": "<username>", "password": "<password>"}
```

### RAG queries

```http
POST /api/rag/{provider}/query
POST /api/rag/query/preprocess
```

```json
{
  "question": "What are the leave policies?",
  "conversation_id": "conv_xxx",
  "top_k": 3,
  "use_llm": true,
  "max_tokens": 256,
  "temperature": 0.1,
  "debug": false
}
```

### Documents

```http
POST /api/rag/documents/add
POST /api/rag/documents/add-file
POST /api/rag/documents/update
POST /api/rag/documents/seed
POST /api/rag/documents/clear
POST /api/rag/documents/{id}/archive
GET  /api/rag/documents/list
GET  /api/rag/documents/{id}/versions
GET  /api/rag/documents/{id}/versions/{version}
GET  /api/rag/documents/{id}/compare
```

### Agents

```http
POST /api/agents/query
GET  /api/agents/workflows?orchestrator_type=autogen
GET  /api/agents/tools
GET  /api/agents/status
POST /api/agents/tools/{tool_name}/test
GET  /api/agents/conversations/{conversation_id}/messages
```

```json
{
  "question": "Plan a 3-day trip to Goa",
  "orchestrator_type": "autogen",
  "workflow": "smart_travel_planner",
  "tools": [],
  "max_steps": 5
}
```

### Conversations

```http
GET    /api/conversations
POST   /api/conversations
GET    /api/conversations/{id}
PUT    /api/conversations/{id}
DELETE /api/conversations/{id}
GET    /api/conversations/{id}/messages
POST   /api/conversations/{id}/restore
```

### Prompt templates

```http
POST   /api/templates
GET    /api/templates
GET    /api/templates/{name}
PUT    /api/templates/{name}
DELETE /api/templates/{name}
POST   /api/templates/test/{name}
```

### Multimodal

```http
POST /api/audio/stt        # speech-to-text (Vosk / Whisper)
POST /api/audio/tts        # text-to-speech (pyttsx3)
POST /api/audio/emotion    # emotion detection
POST /api/vision/ocr       # OCR (Tesseract / PaddleOCR)
POST /api/vision/describe
POST /api/vision/analyze
GET  /api/media/{user_id}/{filename}
```

### Metadata enrichment

```http
POST /api/cleanupdata
GET  /api/cleanupdata/status
GET  /api/cleanupdata/preview/{document_id}
```

### Admin-only

```http
POST /api/rag/sentiment          # SuperAdmin
GET  /api/rag/sentiment/stats    # SuperAdmin
GET  /api/rag/embedding/status   # Manager+
```

---

## Development

### Project structure

```
ai_backend/
├── app/
│   ├── modules/
│   │   ├── agents/
│   │   │   ├── function_tools/       # callable tools
│   │   │   ├── orchestrators/
│   │   │   │   ├── autogen/          # AutoGen orchestrator + workflows/
│   │   │   │   ├── custom/           # LLM-loop orchestrator + workflows/
│   │   │   │   ├── mcp/              # MCP orchestrator
│   │   │   │   ├── crewai/           # CrewAI orchestrator + travel_workflow
│   │   │   │   └── utils/            # tool_registry, plan_normalizer, step_utils
│   │   ├── auth/                     # JWT, RBAC, user/session managers
│   │   ├── config/                   # settings, constants, model configs
│   │   ├── conversation/             # SQLite conversation history
│   │   ├── core/                     # DocumentManager, VersionManager, chunking
│   │   ├── llm/                      # RAGOrchestrator, providers, prompts
│   │   ├── multimodal/               # STT, TTS, OCR, emotion
│   │   ├── vector_db/                # FAISS/Chroma, BM25, reranker, embeddings
│   │   └── integration.py            # DI container
│   ├── api_routes_*.py               # route modules
│   └── main.py
├── archive/                          # retired code (e.g. local_llm/)
├── crew_config/                      # CrewAI agents.yaml and tasks.yaml
├── data/                             # sample documents; data/cleaned/ holds LLM-enriched docs
├── database/                         # SQLite databases
├── documents/                        # design docs, APP_CONTEXT.md, AUTO_GEN.md, openapi.json
├── requirements/                     # optional extras and requirements.lock
├── scripts/                          # setup, check and manual test scripts
├── test_module/                      # pytest suite
├── Dockerfile
├── docker-compose.yml
├── install.bat
├── requirements.txt
└── run_app.py
```

### Adding an agent workflow

1. Create `app/modules/agents/orchestrators/autogen/workflows/my_workflow.py`.
2. Export it from `workflows/__init__.py`.
3. Add it to `AutoGenOrchestrator.AVAILABLE_WORKFLOWS` and `WORKFLOW_REGISTRY`.
4. Add a `_run_my_workflow()` dispatcher in `autogen_orchestrator.py`.
5. Mirror it in `custom/workflows/` and in `crewai/orchestrator.py`, plus its YAML config in `crew_config/`.

### Adding an LLM provider

1. Create a provider class in `app/modules/llm/providers/`.
2. Register it in `provider_factory.py`.
3. Add its name to `LLMProvider` in `app/modules/config/constants.py`. `VALID_PROVIDERS` is derived from that enum.

### Tests

```bash
pytest test_module/ -v
```

---

## Documentation

- [APP_CONTEXT.md](documents/APP_CONTEXT.md): technical architecture reference
- [AUTO_GEN.md](documents/AUTO_GEN.md): AutoGen orchestrator deep-dive
- [Run Local LLM Server](documents/llm_cpp/run_local_llm_cpp.md): llama.cpp server setup

---

## Acknowledgments

FastAPI, FAISS and ChromaDB, Sentence Transformers, llama-cpp-python, AutoGen v0.4, CrewAI, and the OpenAI, Google and Hugging Face APIs.

---

<div align="center">

**Built for the AI community.**
[Report a bug](https://github.com/developer-shubham101/ai_engineer/issues) · [Request a feature](https://github.com/developer-shubham101/ai_engineer/issues)

</div>
