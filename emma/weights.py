"""
Weight loading — download and load only the tensors this node needs.

Instead of loading the full 38GB model, each node downloads only the
safetensor files containing its assigned layers, then extracts just
the relevant tensors into MLX arrays.
"""

import json
from pathlib import Path

import mlx.core as mx
from huggingface_hub import hf_hub_download, snapshot_download

from emma.shard import ShardAssignment, MODEL_ID


def get_model_path() -> Path:
    """Get or download the model config + index (not full weights)."""
    config_path = hf_hub_download(MODEL_ID, "config.json")
    return Path(config_path).parent


def get_weight_index() -> dict:
    """Download and parse the safetensors index."""
    path = hf_hub_download(MODEL_ID, "model.safetensors.index.json")
    with open(path) as f:
        return json.load(f)


def files_for_shard(assignment: ShardAssignment) -> set[str]:
    """Determine which safetensor files this shard needs."""
    index = get_weight_index()
    needed_files = set()

    for key, fname in index["weight_map"].items():
        # Embedding weights
        if assignment.has_embed and key.startswith("model.embed_tokens."):
            needed_files.add(fname)

        # Layer weights
        if "model.layers." in key:
            layer_num = int(key.split("model.layers.")[1].split(".")[0])
            if assignment.layer_start <= layer_num < assignment.layer_end:
                needed_files.add(fname)

        # Head weights (norm + lm_head)
        if assignment.has_head and (
            key.startswith("model.norm.") or key.startswith("lm_head.")
        ):
            needed_files.add(fname)

    return needed_files


def download_shard_weights(assignment: ShardAssignment) -> list[Path]:
    """Download only the safetensor files this shard needs."""
    needed = files_for_shard(assignment)
    paths = []
    for fname in sorted(needed):
        path = hf_hub_download(MODEL_ID, fname)
        paths.append(Path(path))
    return paths


def load_shard_tensors(assignment: ShardAssignment) -> dict[str, mx.array]:
    """Load only the tensors this shard needs into MLX arrays."""
    index = get_weight_index()
    needed_files = files_for_shard(assignment)

    # Download the files we need
    file_paths = {}
    for fname in needed_files:
        path = hf_hub_download(MODEL_ID, fname)
        file_paths[fname] = path

    # Load only our tensors
    tensors = {}
    for key, fname in index["weight_map"].items():
        if fname not in needed_files:
            continue

        keep = False

        # Embedding
        if assignment.has_embed and key.startswith("model.embed_tokens."):
            keep = True

        # Our layers
        if "model.layers." in key:
            layer_num = int(key.split("model.layers.")[1].split(".")[0])
            if assignment.layer_start <= layer_num < assignment.layer_end:
                keep = True

        # Head
        if assignment.has_head and (
            key.startswith("model.norm.") or key.startswith("lm_head.")
        ):
            keep = True

        if keep:
            tensors[key] = None  # placeholder, loaded below

    # Actually load from safetensors
    from safetensors import safe_open

    for fname, path in file_paths.items():
        with safe_open(path, framework="numpy") as f:
            for key in f.keys():
                if key in tensors:
                    tensors[key] = mx.array(f.get_tensor(key))

    return tensors
