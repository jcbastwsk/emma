"""
Head node — drives the pipeline and serves the OpenAI-compatible API.

The head node:
1. Tokenizes input
2. Embeds tokens (first shard)
3. Sends through pipeline
4. Receives logits from last node
5. Samples next token
6. Repeats until done
7. Serves OpenAI-compatible HTTP API
"""

import asyncio
import json
import time
import uuid

import mlx.core as mx
from transformers import AutoTokenizer
from http.server import HTTPServer, BaseHTTPRequestHandler

from emma.shard import MODEL_ID, ShardAssignment
from emma.node import send_msg, recv_msg, tensor_to_bytes, bytes_to_tensor, cache_to_bytes, bytes_to_cache


class PipelineDriver:
    """Drives inference through the distributed pipeline."""

    def __init__(self, shard, assignment: ShardAssignment,
                 next_host: str, next_port: int, return_port: int):
        self.shard = shard
        self.assignment = assignment
        self.next_host = next_host
        self.next_port = next_port
        self.return_port = return_port
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        self._logits_queue: asyncio.Queue = asyncio.Queue()
        self._return_server = None
        self._loop = None  # set when running

    async def start_return_listener(self):
        """Listen for logits returning from the last node."""
        async def handle(reader, writer):
            msg = await recv_msg(reader)
            await self._logits_queue.put(msg)
            writer.close()

        self._return_server = await asyncio.start_server(
            handle, "0.0.0.0", self.return_port
        )
        asyncio.ensure_future(self._return_server.serve_forever())

    def _make_causal_mask(self, seq_len: int, offset: int = 0) -> mx.array:
        """Create causal attention mask."""
        total = offset + seq_len
        mask = mx.full((seq_len, total), -1e9)
        for i in range(seq_len):
            mask[i, :offset + i + 1] = 0
        return mask[None, None, :, :]  # [1, 1, seq, total]

    async def generate_token(self, input_ids: mx.array, cache: list | None,
                              temperature: float = 0.7) -> tuple[int, list]:
        """Run one token through the full pipeline."""
        import sys
        seq_len = input_ids.shape[1]
        offset = 0 if cache is None else (cache[0][0].shape[2] if cache and cache[0] else 0)
        mask = self._make_causal_mask(seq_len, offset)

        print(f"[emma] generate_token: seq_len={seq_len}, offset={offset}", flush=True)

        # Run through our shard (embed + first layers)
        local_cache = cache[:self.assignment.n_layers] if cache else None
        output, new_local_cache = self.shard(input_ids, mask=mask, cache=local_cache)
        mx.eval(output)
        print(f"[emma] Local forward done: {output.shape}", flush=True)

        # Send to next node in pipeline
        msg = {
            "hidden": tensor_to_bytes(output),
            "cache": cache_to_bytes(cache[self.assignment.n_layers:] if cache else []),
            "mask": tensor_to_bytes(mask),
            "seq_len": seq_len,
            "request_id": str(uuid.uuid4()),
        }

        print(f"[emma] Connecting to {self.next_host}:{self.next_port}...", flush=True)
        reader, writer = await asyncio.open_connection(self.next_host, self.next_port)
        print(f"[emma] Connected. Sending {len(msg['hidden']['data'])} bytes...", flush=True)
        await send_msg(writer, msg)
        writer.close()
        await writer.wait_closed()
        print(f"[emma] Sent. Waiting for logits on :{self.return_port}...", flush=True)

        # Wait for logits from last node
        result = await self._logits_queue.get()
        print(f"[emma] Got logits back!", flush=True)
        logits = bytes_to_tensor(result["hidden"])
        remote_cache = bytes_to_cache(result.get("cache", []))

        # Sample
        if temperature > 0:
            logits = logits[:, -1, :] / temperature
            probs = mx.softmax(logits, axis=-1)
            next_token = mx.random.categorical(mx.log(probs))
        else:
            next_token = mx.argmax(logits[:, -1, :], axis=-1)

        token_id = next_token.item()
        full_cache = new_local_cache + remote_cache

        return token_id, full_cache

    async def generate(self, prompt: str, max_tokens: int = 256,
                       temperature: float = 0.7):
        """Generate a full response, yielding tokens as they're produced."""
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        tokens = self.tokenizer.encode(text)
        input_ids = mx.array([tokens])

        cache = None
        generated = []
        t0 = time.perf_counter()

        for i in range(max_tokens):
            if i == 0:
                # Prefill: send all tokens
                token_id, cache = await self.generate_token(input_ids, None, temperature)
            else:
                # Decode: send only new token
                token_id, cache = await self.generate_token(
                    mx.array([[token_id]]), cache, temperature
                )

            if token_id == self.tokenizer.eos_token_id:
                break

            generated.append(token_id)
            text = self.tokenizer.decode([token_id])
            dt = time.perf_counter() - t0
            tok_s = len(generated) / dt if dt > 0 else 0

            yield text, tok_s

        total = time.perf_counter() - t0
        print(f"[emma] Generated {len(generated)} tokens in {total:.1f}s ({len(generated)/total:.1f} tok/s)")


async def run_api(driver: PipelineDriver, port: int = 8080):
    """Run the OpenAI-compatible HTTP API using aiohttp (same event loop)."""
    from aiohttp import web

    async def handle_models(request):
        return web.json_response({
            "object": "list",
            "data": [{"id": "llama-3.3-70b", "object": "model", "owned_by": "emma"}],
        })

    async def handle_health(request):
        return web.json_response({"status": "ok"})

    async def handle_completions(request):
        try:
            body = await request.json()
            messages = body.get("messages", [])
            prompt = messages[-1]["content"] if messages else ""
            max_tokens = body.get("max_tokens", 256)
            temperature = body.get("temperature", 0.7)
            stream = body.get("stream", False)

            if stream:
                resp = web.StreamResponse()
                resp.headers["Content-Type"] = "text/event-stream"
                resp.headers["Cache-Control"] = "no-cache"
                await resp.prepare(request)

                async for tok, _ in driver.generate(prompt, max_tokens, temperature):
                    chunk = {
                        "object": "chat.completion.chunk",
                        "choices": [{"delta": {"content": tok}, "index": 0}],
                    }
                    await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
                await resp.write(b"data: [DONE]\n\n")
                return resp
            else:
                tokens = []
                async for tok, _ in driver.generate(prompt, max_tokens, temperature):
                    tokens.append(tok)

                return web.json_response({
                    "id": f"emma-{uuid.uuid4().hex[:8]}",
                    "object": "chat.completion",
                    "model": body.get("model", "llama-3.3-70b"),
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "".join(tokens)},
                        "finish_reason": "stop",
                    }],
                })
        except Exception as e:
            import traceback
            traceback.print_exc()
            return web.json_response({"error": str(e)}, status=500)

    app = web.Application()
    app.router.add_get("/v1/models", handle_models)
    app.router.add_get("/health", handle_health)
    app.router.add_post("/v1/chat/completions", handle_completions)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", port)
    await site.start()
    print(f"[emma] API server on :{port}", flush=True)
