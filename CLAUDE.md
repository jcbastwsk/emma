# CLAUDE.md

## What Is This

**emma** — distributed Gemma inference across 6 Apple Silicon Mac Minis.

Pipeline-parallel inference: the model is split by layers across nodes
proportional to each node's memory. Activations flow through the pipeline
over TCP. An OpenAI-compatible API runs on the head node.

## Cluster

| Node | RAM | Role |
|------|-----|------|
| node-0 | 24GB | Head (API + largest shard) |
| node-1 | 16GB | Worker |
| node-2 | 16GB | Worker |
| node-3 | 8GB | Worker |
| node-4 | 8GB | Worker |
| node-5 | 8GB | Worker |

## Build & Run

```bash
uv run emma plan              # show shard assignments
uv run emma serve --head      # start head node
uv run emma serve --worker    # start worker node
uv run emma download          # cache model from HuggingFace
```

## Architecture

```
User → API (node-0:8080) → [embed + layers 0-17] → TCP →
  node-1 [layers 18-29] → TCP →
  node-2 [layers 30-41] → TCP →
  node-3 [layers 42-47] → TCP →
  node-4 [layers 48-53] → TCP →
  node-5 [layers 54-57 + head] → TCP → logits back to API
```

mDNS auto-discovery via `_emma._tcp.local.`.
Tensors serialized with msgpack (shape + dtype + raw bytes).

## Key Files

- `emma/shard.py` — Layer assignment algorithm
- `emma/node.py` — Worker: loads layers, processes activations over TCP
- `emma/api.py` — OpenAI-compatible HTTP API on head node
- `emma/discover.py` — mDNS node discovery via zeroconf
- `emma/cli.py` — CLI entry point

## TODO

- [ ] KV cache (currently recomputes full sequence each token)
- [ ] Proper Gemma 4 model loading (currently placeholder layer count)
- [ ] Tensor parallelism option (split within layers, not just across)
- [ ] Connection pooling (reuse TCP between tokens)
- [ ] Speculative decoding
- [ ] Integration with exoclaw agent runtime
