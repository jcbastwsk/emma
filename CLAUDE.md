# CLAUDE.md

## What Is This

**emma** — distributed LLM inference across Apple Silicon via pipeline parallelism.

Split transformer layers across machines proportional to memory. Activations flow over TCP. OpenAI-compatible API on head node.

## Cluster (80GB total)

| Node | RAM | Layers | Role |
|------|-----|--------|------|
| node-0 | 24GB | 0-17 (18) | Head: API + embed + pipeline driver |
| node-1 | 16GB | 18-29 (12) | Worker |
| node-2 | 16GB | 30-41 (12) | Worker |
| node-3 | 8GB | 42-47 (6) | Worker |
| node-4 | 8GB | 48-53 (6) | Worker |
| node-5 | 8GB | 54-59 (6) | Worker + lm_head |

## Build & Run

```bash
uv sync
emma plan                           # show shard assignments
emma download                       # pre-download model
emma head                           # start head node (node-0)
emma worker --node node-1           # start worker (on node-1)
bash scripts/launch-cluster.sh      # launch whole cluster from node-1
bash scripts/stop-cluster.sh        # stop all nodes
bash scripts/status-cluster.sh      # check status
```

## Architecture

```
User -> API (node-0:8080)
  -> embed * scale + layers 0-17 (local MLX)
  -> TCP -> node-1 layers 18-29
  -> TCP -> node-2 layers 30-41
  -> TCP -> node-3 layers 42-47
  -> TCP -> node-4 layers 48-53
  -> TCP -> node-5 layers 54-59 + norm + lm_head
  -> TCP -> logits back to node-0 (port 5578)
  -> sample -> next token
```

## Key Files

- `emma/shard.py` — Cluster topology + layer assignment (MODEL_ID + TOTAL_LAYERS here)
- `emma/model.py` — Model shard: mlx-vlm layer extraction + Gemma 4 sliding/full attention masks
- `emma/head.py` — Pipeline driver + OpenAI-compatible API (aiohttp)
- `emma/node.py` — Pipeline worker: TCP activation relay
- `emma/cli.py` — CLI entry point
- `emma/discover.py` — mDNS auto-discovery (optional)
- `emma/weights.py` — Selective weight downloading

## Model

- Default: dealignai/Gemma-4-31B-JANG_4M-CRACK (abliterated, JANG 5.1-bit mixed quant)
- 60 transformer layers, sliding window + full attention (every 6th layer)
- embed_scale = 73.32 (critical — Gemma 4 scales embeddings)
- Tied embeddings (embed_tokens IS the lm_head via as_linear)

## Critical Implementation Notes

- Gemma 4 DecoderLayer returns single tensor (not tuple), cache is mutated in-place
- Gemma 4 uses mixed attention: sliding_attention (window=1024) for most layers, full_attention every 6th
- Each shard must apply the correct mask per layer type
- embed_scale multiplication is required after embedding — without it, output is garbage

## Protocol

Length-prefixed msgpack over TCP. Each message:
- `hidden`: tensor bytes (shape + dtype + raw data)
- `seq_len`: sequence length
- `request_id`: UUID for tracking

## TODO

- [ ] KV cache passing between nodes (currently recomputes — big perf win)
- [ ] Connection pooling (reuse TCP connections between tokens)
- [ ] Speculative decoding
- [ ] Batch multiple requests
- [ ] Config file instead of hardcoded IPs in shard.py
- [ ] Auto-discovery mode using mDNS
