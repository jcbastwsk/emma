"""
Node worker — loads assigned layers and serves the pipeline.

Protocol:
  1. Length-prefixed msgpack messages over TCP
  2. Messages carry: tensor data, shape, dtype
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
    return {
        "shape": list(t.shape),
        "dtype": DTYPE_TO_STR.get(t.dtype, "float32"),
        "data": bytes(memoryview(t)),
    }


def bytes_to_tensor(d: dict) -> mx.array:
    """Deserialize a tensor from msgpack dict."""
    dtype = STR_TO_DTYPE[d["dtype"]]
    arr = mx.array(memoryview(d["data"]).cast("B")).view(dtype)
    return arr.reshape(d["shape"])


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
        hidden = bytes_to_tensor(msg["hidden"])

        # Create causal mask for this sequence
        seq_len = hidden.shape[1]
        mask = mx.where(
            mx.triu(mx.ones((seq_len, seq_len)), k=1).astype(mx.bool_),
            mx.array(-1e9),
            mx.array(0.0),
        )[None, None, :, :]

        # Forward through our layers
        output = self.shard.forward(hidden, mask=mask)
        mx.eval(output)

        return {
            "hidden": tensor_to_bytes(output),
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
            reader, writer = await asyncio.open_connection(self.head_host, self.head_port + 1)
            await send_msg(writer, msg)
            writer.close()
            await writer.wait_closed()

    async def handle_connection(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        """Handle an incoming pipeline message."""
        import sys, traceback
        a = self.assignment
        try:
            print(f"[emma] {a.node.name}: receiving...", flush=True)
            msg = await recv_msg(reader)
            t0 = time.perf_counter()
            result = await self.process(msg)
            dt = time.perf_counter() - t0
            print(f"[emma] {a.node.name} layers {a.layer_start}-{a.layer_end-1}: {dt*1000:.0f}ms", flush=True)
            await self.forward_to_next(result)
            print(f"[emma] {a.node.name}: forwarded", flush=True)
        except Exception as e:
            print(f"[emma] ERROR {a.node.name}: {e}", file=sys.stderr, flush=True)
            traceback.print_exc(file=sys.stderr)
        finally:
            writer.close()

    async def serve(self):
        """Start listening for pipeline messages."""
        a = self.assignment
        server = await asyncio.start_server(
            self.handle_connection, "0.0.0.0", a.node.port
        )
        print(f"[emma] {a.node.name} serving layers {a.layer_start}-{a.layer_end-1} on :{a.node.port}", flush=True)
        async with server:
            await server.serve_forever()
