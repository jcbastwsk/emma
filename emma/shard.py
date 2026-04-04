"""
Layer-based model sharding for heterogeneous Apple Silicon nodes.

Gemma 4 31B has ~58 transformer layers. We split them across nodes
proportional to available memory:

    node-0: 24GB → layers 0-17   (18 layers, ~30%)
    node-1: 16GB → layers 18-29  (12 layers, ~20%)
    node-2: 16GB → layers 30-41  (12 layers, ~20%)
    node-3:  8GB → layers 42-47  (6 layers,  ~10%)
    node-4:  8GB → layers 48-53  (6 layers,  ~10%)
    node-5:  8GB → layers 54-57  (4 layers + lm_head, ~10%)

Each node loads only its assigned layers into MLX.
Activations are passed between nodes over TCP using msgpack.
"""

from dataclasses import dataclass


@dataclass
class NodeSpec:
    name: str
    host: str
    memory_gb: int
    port: int = 5577


@dataclass
class ShardAssignment:
    node: NodeSpec
    layer_start: int
    layer_end: int  # exclusive
    has_embed: bool = False
    has_head: bool = False


def plan_shards(nodes: list[NodeSpec], total_layers: int) -> list[ShardAssignment]:
    """Assign layers to nodes proportional to their memory."""
    total_mem = sum(n.memory_gb for n in nodes)
    assignments = []
    cursor = 0

    for i, node in enumerate(nodes):
        share = node.memory_gb / total_mem
        n_layers = max(1, round(total_layers * share))

        # Last node gets whatever remains
        if i == len(nodes) - 1:
            n_layers = total_layers - cursor

        end = min(cursor + n_layers, total_layers)
        assignments.append(ShardAssignment(
            node=node,
            layer_start=cursor,
            layer_end=end,
            has_embed=(cursor == 0),
            has_head=(end == total_layers),
        ))
        cursor = end

    return assignments


# Default cluster topology
DEFAULT_NODES = [
    NodeSpec("node-0", "node-0.local", 24),
    NodeSpec("node-1", "node-1.local", 16),
    NodeSpec("node-2", "node-2.local", 16),
    NodeSpec("node-3", "node-3.local", 8),
    NodeSpec("node-4", "node-4.local", 8),
    NodeSpec("node-5", "node-5.local", 8),
]
