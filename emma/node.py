"""
Node worker — loads assigned layers and processes activations.

Each node:
1. Downloads only its shard of the model weights from HuggingFace
2. Loads them into MLX
3. Listens on TCP for incoming activations
4. Runs forward pass through its layers
5. Sends activations to the next node in the pipeline
"""

import asyncio
import struct
from pathlib import Path

import msgpack
import mlx.core as mx
import mlx.nn as nn

from emma.shard import ShardAssignment

HEADER_FMT = "!I"  # 4-byte big-endian length prefix
HEADER_SIZE = struct.calcsize(HEADER_FMT)


async def send_tensor(writer: asyncio.StreamWriter, tensor: mx.array):
    """Send an MLX tensor over TCP with length prefix."""
    # Evaluate lazy tensor, convert to bytes
    mx.eval(tensor)
    data = msgpack.packb({
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "data": bytes(memoryview(tensor)),
    })
    writer.write(struct.pack(HEADER_FMT, len(data)))
    writer.write(data)
    await writer.drain()


async def recv_tensor(reader: asyncio.StreamReader) -> mx.array:
    """Receive an MLX tensor from TCP."""
    header = await reader.readexactly(HEADER_SIZE)
    length = struct.unpack(HEADER_FMT, header)[0]
    data = await reader.readexactly(length)
    msg = msgpack.unpackb(data)

    dtype_map = {
        "float16": mx.float16,
        "bfloat16": mx.bfloat16,
        "float32": mx.float32,
    }
    arr = mx.array(
        memoryview(msg["data"]).cast("B"),
        dtype=mx.uint8,
    ).view(dtype_map[msg["dtype"]])
    return arr.reshape(msg["shape"])


class ShardWorker:
    """Runs a shard of the model on this node."""

    def __init__(self, assignment: ShardAssignment, model_path: Path):
        self.assignment = assignment
        self.model_path = model_path
        self.layers: list[nn.Module] = []
        self.embed = None
        self.head = None
        self.norm = None

    def load(self):
        """Load only this node's layers from safetensors files."""
        from mlx_lm.utils import load_model, get_model_path

        # Load full config but only materialize our layers
        model_path = get_model_path(str(self.model_path))
        model, tokenizer = load_model(model_path)

        # Extract our layers
        all_layers = model.model.layers
        self.layers = [all_layers[i] for i in range(
            self.assignment.layer_start,
            self.assignment.layer_end,
        )]

        if self.assignment.has_embed:
            self.embed = model.model.embed_tokens

        if self.assignment.has_head:
            self.head = model.lm_head
            self.norm = model.model.norm

        # Free layers we don't need
        del model
        mx.metal.clear_cache()

    def forward(self, x: mx.array) -> mx.array:
        """Run forward pass through our layers."""
        if self.assignment.has_embed:
            x = self.embed(x)

        for layer in self.layers:
            x = layer(x)

        if self.assignment.has_head:
            x = self.norm(x)
            x = self.head(x)

        return x

    async def serve(self, next_host: str | None = None, next_port: int | None = None):
        """Listen for activations, process, forward to next node."""
        a = self.assignment

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
            while True:
                try:
                    x = await recv_tensor(reader)
                    y = self.forward(x)

                    if next_host:
                        # Forward to next node
                        nr, nw = await asyncio.open_connection(next_host, next_port)
                        await send_tensor(nw, y)
                        nw.close()
                        await nw.wait_closed()
                    else:
                        # We're the last node — send logits back to requester
                        await send_tensor(writer, y)
                except asyncio.IncompleteReadError:
                    break

            writer.close()

        server = await asyncio.start_server(handle, "0.0.0.0", a.node.port)
        print(f"[emma] {a.node.name} serving layers {a.layer_start}-{a.layer_end - 1} on :{a.node.port}")

        async with server:
            await server.serve_forever()
