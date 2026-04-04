"""
OpenAI-compatible API server.

Runs on the head node (node-0). Receives chat completion requests,
tokenizes, sends token IDs to the first shard, collects logits
from the last shard, decodes, streams back.
"""

import asyncio
import json
import time
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import AsyncIterator

import mlx.core as mx

from emma.node import send_tensor, recv_tensor
from emma.shard import ShardAssignment


class EmmaAPI:
    """Minimal OpenAI-compatible API that drives the pipeline."""

    def __init__(self, assignments: list[ShardAssignment], tokenizer):
        self.assignments = assignments
        self.tokenizer = tokenizer
        self.first = assignments[0]
        self.last = assignments[-1]

    async def generate(self, prompt: str, max_tokens: int = 256, temperature: float = 0.7) -> AsyncIterator[str]:
        """Generate tokens by driving the shard pipeline."""
        tokens = self.tokenizer.encode(prompt)
        input_ids = mx.array([tokens])

        for _ in range(max_tokens):
            # Send to first node
            reader, writer = await asyncio.open_connection(
                self.first.node.host, self.first.node.port
            )
            await send_tensor(writer, input_ids)

            # Receive logits from last node
            logits = await recv_tensor(reader)
            writer.close()
            await writer.wait_closed()

            # Sample next token
            if temperature > 0:
                logits = logits[:, -1, :] / temperature
                probs = mx.softmax(logits, axis=-1)
                next_token = mx.random.categorical(mx.log(probs))
            else:
                next_token = mx.argmax(logits[:, -1, :], axis=-1)

            next_token_int = next_token.item()

            # Check for EOS
            if next_token_int == self.tokenizer.eos_token_id:
                break

            yield self.tokenizer.decode([next_token_int])

            # Append for next iteration (KV cache TODO)
            input_ids = mx.concatenate([input_ids, next_token.reshape(1, 1)], axis=1)


def make_handler(emma_api: EmmaAPI):
    """Create HTTP handler with access to the emma API."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/v1/models":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({
                    "object": "list",
                    "data": [{
                        "id": "gemma-4-31b",
                        "object": "model",
                        "owned_by": "emma",
                    }]
                }).encode())

        def do_POST(self):
            if self.path == "/v1/chat/completions":
                length = int(self.headers["Content-Length"])
                body = json.loads(self.rfile.read(length))

                messages = body.get("messages", [])
                prompt = "\n".join(m["content"] for m in messages)
                max_tokens = body.get("max_tokens", 256)
                stream = body.get("stream", False)

                if stream:
                    self._stream_response(prompt, max_tokens)
                else:
                    self._sync_response(prompt, max_tokens, body.get("model", "gemma-4-31b"))

        def _sync_response(self, prompt, max_tokens, model):
            loop = asyncio.new_event_loop()
            tokens = []
            async def collect():
                async for tok in emma_api.generate(prompt, max_tokens):
                    tokens.append(tok)
            loop.run_until_complete(collect())
            text = "".join(tokens)

            resp = {
                "id": f"emma-{int(time.time())}",
                "object": "chat.completion",
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }],
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode())

        def _stream_response(self, prompt, max_tokens):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            loop = asyncio.new_event_loop()

            async def stream():
                async for tok in emma_api.generate(prompt, max_tokens):
                    chunk = {
                        "object": "chat.completion.chunk",
                        "choices": [{"delta": {"content": tok}, "index": 0}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            loop.run_until_complete(stream())

        def log_message(self, format, *args):
            pass  # quiet

    return Handler
