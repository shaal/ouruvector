# OuroVector

Local-first self-improving reasoning engine combining **Ouro** latent-loop
inference with **ruvector** self-learning vector/graph storage.

OuroVector ingests your documents, builds a knowledge graph with learned
retrieval edges, and answers questions using an entropy-gated recurrent
reasoning loop -- all running on your own hardware.

## Architecture

```
                    +------------------+
                    |   Web UI (3000)  |   Next.js + React + Tailwind
                    +--------+---------+
                             |
                             | REST /api/*  (proxied)
                             v
                    +------------------+
                    |  Server (3001)   |   Hono + ruvector + GNN reranker
                    |  - /api/ask      |
                    |  - /api/ingest   |
                    |  - /api/stats    |
                    +--------+---------+
                             |
              +--------------+--------------+
              |                             |
              v                             v
   +-------------------+        +----------------------+
   | ruvector Store    |        | Ouro Inference (8000)|
   | - Vector search   |        | - Looped reasoning   |
   | - Graph edges     |        | - Entropy exit gate  |
   | - GNN reranking   |        | - GPU / CPU auto     |
   | - Self-learning   |        | - 1.4B or 2.6B model |
   +-------------------+        +----------------------+
```

## Quick Start

### Prerequisites

- Node.js >= 22
- pnpm >= 9
- Python >= 3.12 (for the inference service)
- NVIDIA GPU recommended (CPU works but is slower)

### One-Command Setup

```bash
pnpm install && pnpm dev
```

This starts the Node.js server on port 3001 and the Next.js UI on port 3000.

### Start the Ouro Inference Service

In a separate terminal:

```bash
pnpm ouro:setup          # install Python dependencies
pnpm ouro:start          # start on port 8000 (lazy-loads model)
```

Or load the model immediately at startup:

```bash
cd services/ouro-inference
python main.py --preload --model 1.4B
```

### Docker Setup

Launch the entire stack with one command:

```bash
docker compose up --build
```

Services:

| Service | Port | Description |
|---------|------|-------------|
| web     | 3000 | Next.js UI  |
| server  | 3001 | API server  |
| ouro    | 8000 | Inference   |

To run without a GPU (CPU-only), remove the `deploy.resources.reservations`
block from `docker-compose.yml`.

## Adding Documents

POST documents to the server:

```bash
curl -X POST http://localhost:3001/api/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "documents": [
      {
        "content": "Your document text here.",
        "title": "My First Document",
        "source": "manual"
      }
    ]
  }'
```

Documents are chunked, embedded, and stored in the ruvector graph. The GNN
reranker learns retrieval patterns over time from user interactions.

## Asking Questions

```bash
curl -X POST http://localhost:3001/api/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What does the document say about X?",
    "maxLoops": 8,
    "temperature": 0.0,
    "useOuro": true
  }'
```

Response includes the answer plus metadata:

```json
{
  "answer": "According to the documents...",
  "metadata": {
    "loopsUsed": 4,
    "latencyMs": 1230,
    "confidence": 0.87,
    "model": "ByteDance-Seed/Ouro-1.4B",
    "retrievedDocuments": 5,
    "gnnReranked": true,
    "exitReason": "gate"
  }
}
```

## Switching Between Ouro and Fallback Models

The inference service tries to load the requested Ouro model first. If the
weights are not cached locally, it falls back through a list of compatible
models:

1. `ByteDance-Seed/Ouro-1.4B` (default)
2. `ByteDance-Seed/Ouro-2.6B`
3. `Qwen/Qwen2.5-1.5B-Instruct` (fallback)
4. `microsoft/phi-2` (fallback)

To pre-download a specific model:

```bash
huggingface-cli download ByteDance-Seed/Ouro-1.4B
```

To switch models, set the `MODEL_NAME` environment variable or use the
`--model` CLI flag:

```bash
python services/ouro-inference/main.py --model 2.6B --preload
```

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_NAME` | `ByteDance-Seed/Ouro-1.4B` | HuggingFace model ID or alias |
| `HF_HOME` | `~/.cache/huggingface` | Model cache directory |
| `OURO_SERVICE_URL` | `http://localhost:8000` | Inference service URL |
| `DATA_DIR` | `./data` | ruvector data directory |
| `PORT` | varies per service | Bind port |
| `LOG_LEVEL` | `INFO` | Python logging level |
| `EMBEDDING_MODEL` | `Xenova/bge-small-en-v1.5` | Embedding model for retrieval |

### Application Settings

Settings are adjustable through the web UI and affect reasoning behavior:

| Setting | Default | Description |
|---------|---------|-------------|
| `modelSize` | `2.6B` | Ouro model variant |
| `maxLoops` | `8` | Maximum reasoning iterations |
| `temperature` | `0.0` | Sampling temperature |
| `autoFeedback` | `true` | Auto-learn from interactions |
| `useOuro` | `true` | Use Ouro inference (vs direct LLM) |
| `retrievalK` | `12` | Number of documents to retrieve |
| `gnnRerank` | `true` | Apply GNN reranking to results |

## Performance Notes

- **GPU recommended**: A 6+ GB VRAM GPU runs the 1.4B model comfortably.
  The 2.6B model needs 8+ GB VRAM with float16.
- **CPU mode**: Works but expect 10-30x slower inference. Set
  `torch_dtype=float32` automatically.
- **First request**: Cold-start includes model download (several GB) and
  loading. Subsequent requests are fast.
- **Loop count**: More loops improve answer quality but increase latency
  linearly. The entropy gate typically exits in 3-5 loops.
- **GNN reranking**: Adds minimal overhead (~5ms) but significantly improves
  retrieval relevance after a few hundred interactions.
- **Memory**: The 1.4B model uses approximately 3 GB RAM/VRAM. The 2.6B
  model uses approximately 6 GB.

## API Reference

### Inference Service (port 8000)

#### `GET /health`

Returns model status.

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_name": "ByteDance-Seed/Ouro-1.4B",
  "device": "cuda"
}
```

#### `POST /reason`

Run looped reasoning.

**Request:**

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `context` | string | yes | - | Document context |
| `question` | string | yes | - | User question |
| `max_loops` | int | no | 8 | Max iterations (1-64) |
| `temperature` | float | no | 0.0 | Sampling temp (0-2) |

**Response:**

| Field | Type | Description |
|-------|------|-------------|
| `answer` | string | Generated answer |
| `loops_used` | int | Iterations executed |
| `exit_reason` | string | "gate", "max_loops", or "convergence" |
| `confidence` | float | Exit gate confidence (0-1) |
| `trace` | array | Per-loop entropy and gate values |

### Server API (port 3001)

#### `POST /api/ask` -- Ask a question
#### `POST /api/ingest` -- Ingest documents
#### `GET /api/stats` -- System statistics
#### `GET /api/sessions` -- List chat sessions
#### `GET /health` -- Server health check

## Project Structure

```
ouruvector/
  packages/
    server/          # Hono API server + ruvector integration
    web/             # Next.js frontend
    shared/          # Shared TypeScript types
  services/
    ouro-inference/  # Python inference service
  data/              # ruvector data (gitignored)
  models/            # HuggingFace model cache (gitignored)
  docs/              # Documentation
```

## License

MIT
