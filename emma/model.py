"""
Gemma 4 31B sharded model — uses mlx-vlm's native implementation.

Instead of reimplementing Gemma's complex architecture (sliding/full attention,
dual head dims, custom RoPE), we load the full model via mlx-vlm and extract
only the layers this shard needs, freeing the rest from memory.
"""

import gc
import mlx.core as mx
import mlx.nn as nn
from pathlib import Path

from emma.shard import ShardAssignment, MODEL_ID


class GemmaShard:
    """A shard of Gemma 4 — wraps mlx-vlm's native model with layer extraction."""

    def __init__(self, assignment: ShardAssignment):
        self.assignment = assignment
        self.model = None
        self.tokenizer = None
        self._full_layers = None

    def load(self):
        """Load model via mlx-vlm, keep only our layers."""
        from mlx_vlm import load as vlm_load

        print(f"[emma] Loading full model for layer extraction...", flush=True)
        model, processor = vlm_load(MODEL_ID)

        self.tokenizer = processor.tokenizer

        # Extract the text model
        text_model = model.language_model.model

        # Keep references to what we need
        all_layers = text_model.layers
        our_layers = [all_layers[i] for i in range(
            self.assignment.layer_start,
            self.assignment.layer_end,
        )]

        self.embed = text_model.embed_tokens if self.assignment.has_embed else None
        self.norm = text_model.norm if self.assignment.has_head else None
        self.lm_head = model.language_model.lm_head if self.assignment.has_head else None
        self.layers = our_layers

        # Store config for mask generation
        self.config = text_model

        # Free layers we don't need
        kept = set(range(self.assignment.layer_start, self.assignment.layer_end))
        for i in range(len(all_layers)):
            if i not in kept:
                all_layers[i] = None

        # Free vision model entirely
        model.vision_tower = None
        model.embed_vision = None

        mx.clear_cache()
        gc.collect()

        n = self.assignment.n_layers
        print(f"[emma] Kept {n} layers ({self.assignment.layer_start}-{self.assignment.layer_end - 1})", flush=True)

    def forward(self, x: mx.array, mask=None, cache=None) -> mx.array:
        """Forward pass through our layers."""
        if self.assignment.has_embed and x.dtype in (mx.int32, mx.uint32):
            x = self.embed(x)

        for layer in self.layers:
            # Gemma4 DecoderLayer returns a single tensor, cache is mutated in-place
            x = layer(x, mask=mask, cache=None)

        if self.assignment.has_head:
            x = self.norm(x)
            if self.lm_head is not None:
                x = self.lm_head(x)

        return x
