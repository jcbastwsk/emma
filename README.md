# emma

Distributed LLM inference across Apple Silicon nodes. Pipeline parallelism over TCP — split a model's layers across machines proportional to their memory, flow activations through the pipe, get an OpenAI-compatible API out the other end.

No orchestrator. No container runtime. No Kubernetes. Just raw TCP and MLX.

## Why

You have multiple Macs. You have a model too big for any one of them. Shard the layers across the cluster and run inference at the speed of your slowest node, not the speed of your smallest machine's memory.

emma splits transformer layers proportional to each node's RAM. A 6-node cluster with mixed 8GB/16GB/24GB machines can run a 31B parameter model that none of them could load alone.

## How it works

```
User request
  -> API (node-0:8080)
  -> embed + layers 0-17 (node-0, 24GB)
  -> TCP -> layers 18-29 (node-1, 16GB)
  -> TCP -> layers 30-41 (node-2, 16GB)
  -> TCP -> layers 42-47 (node-3, 8GB)
  -> TCP -> layers 48-53 (node-4, 8GB)
  -> TCP -> layers 54-59 + lm_head (node-5, 8GB)
  -> TCP -> logits back to node-0
  -> sample -> next token
```

Each node loads the full model via mlx-vlm, extracts only its assigned layers, frees the rest. Memory footprint per node is proportional to its share.

## Quickstart

```bash
# Install on every node
uv pip install emma

# Or clone and install from source
git clone https://github.com/jcbastwsk/emma.git
cd emma
uv sync

# See the shard plan
emma plan

# On the head node (node-0):
emma head

# On each worker:
emma worker --node node-1
emma worker --node node-2
# ...etc

# Or launch the whole cluster from homebase:
bash scripts/launch-cluster.sh
```

## Configure your cluster

Edit `emma/shard.py` to match your machines:

```python
DEFAULT_NODES = [
    NodeSpec("node-0", "192.168.1.10", 24),  # name, IP, RAM in GB
    NodeSpec("node-1", "192.168.1.11", 16),
    NodeSpec("node-2", "192.168.1.12", 16),
    NodeSpec("node-3", "192.168.1.13", 8),
]
```

Layer assignment is automatic — proportional to memory.

## Change the model

Edit `MODEL_ID` and `TOTAL_LAYERS` in `emma/shard.py`:

```python
MODEL_ID = "mlx-community/gemma-4-31b-it-4bit"  # any mlx-vlm model
TOTAL_LAYERS = 60
```

Tested with:
- Gemma 4 31B (60 layers)
- Llama 3.3 70B 4-bit (80 layers)
- Any model loadable by mlx-vlm

## API

OpenAI-compatible on the head node:

```bash
curl http://node-0:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma-4-31b",
    "messages": [{"role": "user", "content": "hello"}],
    "max_tokens": 256,
    "stream": true
  }'
```

Endpoints:
- `POST /v1/chat/completions` — chat (streaming + non-streaming)
- `GET /v1/models` — list loaded model
- `GET /health` — health check

## Architecture

| File | What |
|------|------|
| `emma/shard.py` | Cluster topology + layer assignment |
| `emma/model.py` | MLX model with layer extraction + Gemma 4 attention handling |
| `emma/head.py` | Pipeline driver + API server |
| `emma/node.py` | Worker node — TCP relay + forward |
| `emma/cli.py` | CLI entry point |
| `emma/discover.py` | mDNS auto-discovery (optional) |
| `emma/weights.py` | Selective weight downloading |

## Protocol

Length-prefixed msgpack over TCP. Each message carries:
- `hidden`: serialized MLX tensor (shape + dtype + raw bytes)
- `seq_len`: sequence length
- `request_id`: UUID for tracking

No KV cache passing yet — full recompute each token. ~0.7 tok/s on a 6-node cluster. KV cache relay is the obvious next perf win.

## Requirements

- macOS with Apple Silicon (M1/M2/M3/M4)
- Python 3.12+
- SSH access between all nodes
- All nodes on the same LAN

## License

MIT
