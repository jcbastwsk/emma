"""
Node worker — loads assigned layers and serves the pipeline.

Protocol:
  1. Length-prefixed msgpack messages over TCP
  2. Messages carry: tensor data, shape, dtype, cache state, sequence metadata
  3. Pipeline flows: node-0 → node-1 → ... → node-N → logits back to node-0
"""

import asyncio
import struct
import time

import msgpack
import mlx.core as mx

from emma.shard import ShardAssignment

HEADER_FMT = "!I"  # 4-byte big-endian length prefix
HEADER_SIZE = struct.calcsize(HEADER_FMT)

DTYPE_TO_STR = {mx.float16: "float16", mx.bfloat16: "bfloat16", mx.float32: "float32"}
STR_TO_DTYPE = {v: k for k, v in DTYPE_TO_STR.items()}


async def send_msg(writer: asyncio.StreamWriter, msg: dict):
    """Send a msgpack message with length prefix."""
    data = msgpack.packb(msg, use_bin_type=True)
    writer.write(struct.pack(HEADER_FMT, len(data)))
    writer.write(data)
    await writer.drain()


async def recv_msg(reader: asyncio.StreamReader) -> dict:
    """Receive a msgpack message with length prefix."""
    header = await reader.readexactly(HEADER_SIZE)
    length = struct.unpack(HEADER_FMT, header)[0]
    data = await reader.readexactly(length)
    return msgpack.unpackb(data, raw=False)


def tensor_to_bytes(t: mx.array) -> dict:
    """Serialize an MLX tensor to a dict for msgpack."""
    mx.eval(t)
    # Ensure contiguous and get raw bytes
    t_contig = mx.array(t)  # force contiguous
    return {
        "shape": list(t.shape),
        "dtype": DTYPE_TO_STR.get(t.dtype, "float32"),
        "data": bytes(memoryview(t)),
    }


def bytes_to_tensor(d: dict) -> mx.array:
    """Deserialize a tensor from msgpack dict."""
    dtype = STR_TO_DTYPE[d["dtype"]]
    nbytes_per_elem = {mx.float16: 2, mx.bfloat16: 2, mx.float32: 4}[dtype]
    arr = mx.array(memoryview(d["data"]).cast("B")).view(dtype)
    return arr.reshape(d["shape"])


def cache_to_bytes(cache: list) -> list:
    """Serialize KV cache for transmission."""
    result = []
    for entry in cache:
        if entry is None:
            result.append(None)
        else:
            k, v = entry
            result.append({
                "k": tensor_to_bytes(k),
                "v": tensor_to_bytes(v),
            })
    return result


def bytes_to_cache(data: list) -> list:
    """Deserialize KV cache."""
    result = []
    for entry in data:
        if entry is None:
            result.append(None)
        else:
            result.append((
                bytes_to_tensor(entry["k"]),
                bytes_to_tensor(entry["v"]),
            ))
    return result


class PipelineNode:
    """A node in the inference pipeline."""

    def __init__(self, shard, assignment: ShardAssignment,
                 next_host: str | None = None, next_port: int | None = None,
                 head_host: str | None = None, head_port: int | None = None):
        self.shard = shard
        self.assignment = assignment
        self.next_host = next_host
        self.next_port = next_port
        self.head_host = head_host
        self.head_port = head_port

    async def process(self, msg: dict) -> dict:
        """Process a pipeline message through this shard."""
        # Decode hidden states
        hidden = bytes_to_tensor(msg["hidden"])
        raw_cache = msg.get("cache", [])
        if not raw_cache:
            cache = [None] * self.assignment.n_layers
        else:
            cache = bytes_to_cache(raw_cache)
            # Pad if cache doesn't have enough entries
            while len(cache) < self.assignment.n_layers:
                cache.append(None)
        # Each node creates its own causal mask based on sequence length
        seq_len = hidden.shape[1]
        # Upper triangular = future positions masked out
        mask = mx.where(
            mx.triu(mx.ones((seq_len, seq_len)), k=1).astype(mx.bool_),
            mx.array(-1e9),
            mx.array(0.0),
        )[None, None, :, :]  # [1, 1, seq, seq]

        # Forward through our layers
        output, new_cache = self.shard(hidden, mask=mask, cache=cache)
        mx.eval(output)

        # Don't pass KV cache between nodes — each node keeps its own
        return {
            "hidden": tensor_to_bytes(output),
            "cache": [],
            "mask": None,
            "seq_len": msg.get("seq_len"),
            "request_id": msg.get("request_id"),
        }

    async def forward_to_next(self, msg: dict):
        """Send processed activations to next node or back to head."""
        if self.next_host:
            reader, writer = await asyncio.open_connection(self.next_host, self.next_port)
            await send_msg(writer, msg)
            writer.close()
            await writer.wait_closed()
        elif self.head_host:
            # Last node — send logits back to head
            reader, writer = await asyncio.open_connection(self.head_host, self.head_port + 1)
            await send_msg(writer, msg)
            writer.close()
            await writer.wait_closed()

    async def handle_connection(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        """Handle an incoming pipeline message."""
        import sys, traceback
        a = self.assignment
        try:
            print(f"[emma] {a.node.name}: connection received, reading...", flush=True)
            msg = await recv_msg(reader)
            print(f"[emma] {a.node.name}: got {len(msg.get('hidden',{}).get('data',b''))} bytes, processing...", flush=True)
            t0 = time.perf_counter()
            result = await self.process(msg)
            dt = time.perf_counter() - t0
            print(f"[emma] {a.node.name} layers {a.layer_start}-{a.layer_end-1}: {dt*1000:.1f}ms", flush=True)
            print(f"[emma] {a.node.name}: forwarding to next...", flush=True)
            await self.forward_to_next(result)
            print(f"[emma] {a.node.name}: done", flush=True)
        except Exception as e:
            print(f"[emma] ERROR on {a.node.name}: {e}", file=sys.stderr, flush=True)
            traceback.print_exc(file=sys.stderr)
            sys.stderr.flush()
        finally:
            writer.close()

    async def serve(self):
        """Start listening for pipeline messages."""
        a = self.assignment
        server = await asyncio.start_server(
            self.handle_connection, "0.0.0.0", a.node.port
        )
        print(f"[emma] {a.node.name} serving layers {a.layer_start}-{a.layer_end-1} on :{a.node.port}")
        async with server:
            await server.serve_forever()
