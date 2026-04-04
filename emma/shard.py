"""
Layer-based model sharding for heterogeneous Apple Silicon nodes.

Llama 3.3 70B has 80 transformer layers. We split them across nodes
proportional to available memory:

    node-0: 24GB → 24 layers (30%)
    node-1: 16GB → 16 layers (20%)
    node-2: 16GB → 16 layers (20%)
    node-3:  8GB →  8 layers (10%)
    node-4:  8GB →  8 layers (10%)
    node-5:  8GB →  8 layers (10%)

Each node loads only its assigned layers + weights into MLX.
Activations pass between nodes over TCP using msgpack.
"""

from dataclasses import dataclass, field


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
    weight_files: list[str] = field(default_factory=list)

    @property
    def n_layers(self) -> int:
        return self.layer_end - self.layer_start


def plan_shards(nodes: list[NodeSpec], total_layers: int) -> list[ShardAssignment]:
    """Assign layers to nodes proportional to their memory."""
    total_mem = sum(n.memory_gb for n in nodes)
    assignments = []
    cursor = 0

    for i, node in enumerate(nodes):
        share = node.memory_gb / total_mem
        n_layers = max(1, round(total_layers * share))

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


# Default cluster topology (hardcoded IPs for reliable routing)
DEFAULT_NODES = [
    NodeSpec("node-0", "192.168.254.75", 24),
    NodeSpec("node-1", "192.168.254.94", 16),
    NodeSpec("node-2", "192.168.254.79", 16),
    NodeSpec("node-3", "192.168.254.171", 8),
    NodeSpec("node-4", "192.168.254.78", 8),
    NodeSpec("node-5", "192.168.254.81", 8),
]

# Llama 3.3 70B 4-bit
MODEL_ID = "mlx-community/Llama-3.3-70B-Instruct-4bit"
TOTAL_LAYERS = 80
