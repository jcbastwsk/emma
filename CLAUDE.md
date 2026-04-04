# CLAUDE.md

## What Is This

**emma** — distributed Llama 3.3 70B 4-bit inference across 6 Apple Silicon Mac Minis.

Pipeline-parallel: model split by layers proportional to node memory.
Activations flow over TCP. OpenAI-compatible API on head node.

## Cluster (80GB total)

| Node | RAM | Layers | Role |
|------|-----|--------|------|
| node-0 | 24GB | 0-23 (24) | Head: API + embed + pipeline driver |
| node-1 | 16GB | 24-39 (16) | Worker |
| node-2 | 16GB | 40-55 (16) | Worker |
| node-3 | 8GB | 56-63 (8) | Worker |
| node-4 | 8GB | 64-71 (8) | Worker |
| node-5 | 8GB | 72-79 (8) | Worker + lm_head |

## Build & Run

```bash
uv run emma plan                    # show shard assignments
uv run emma download                # download full model
uv run emma download --shard node-1 # download only node-1's weights
uv run emma head                    # start head node (node-0)
uv run emma worker --node node-1    # start worker (on node-1)
```

## Architecture

```
User → API (node-0:8080)
  → embed + layers 0-23 (local MLX)
  → TCP → node-1 layers 24-39
  → TCP → node-2 layers 40-55
  → TCP → node-3 layers 56-63
  → TCP → node-4 layers 64-71
  → TCP → node-5 layers 72-79 + lm_head
  → TCP → logits back to node-0 (port 5578)
  → sample → next token
```

## Key Files

- `emma/shard.py` — Cluster topology + layer assignment algorithm
- `emma/model.py` — Llama architecture in MLX (supports partial layer loading)
- `emma/weights.py` — Selective weight downloading + loading from safetensors
- `emma/node.py` — Pipeline worker: TCP activation relay
- `emma/head.py` — Pipeline driver + OpenAI-compatible API
- `emma/discover.py` — mDNS auto-discovery
- `emma/cli.py` — CLI entry point

## Model

- Llama 3.3 70B Instruct 4-bit (mlx-community/Llama-3.3-70B-Instruct-4bit)
- 80 transformer layers, GQA (64 heads, 8 KV heads)
- ~38GB total, 8 safetensor files
- Quantized: 4-bit affine, group_size=64

## Protocol

Length-prefixed msgpack over TCP. Each message:
- `hidden`: tensor bytes (shape + dtype + raw data)
- `cache`: serialized KV cache per layer
- `mask`: causal attention mask
- `request_id`: UUID for tracking

## TODO

- [ ] KV cache passing between nodes (currently recomputes — big perf win)
- [ ] Connection pooling (reuse TCP connections between tokens)
- [ ] Quantized weight loading (currently loads as float, need to handle 4-bit)
- [ ] Speculative decoding
- [ ] Batch multiple requests
- [ ] Integration with exoclaw agent runtime
- [ ] Gossip-based model improvement (coral/autoresearch)
