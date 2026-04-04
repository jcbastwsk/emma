"""
emma CLI — run distributed Gemma inference.

Usage:
    emma serve                    # auto-discover nodes, start pipeline
    emma serve --head             # run as head node (API + first shard)
    emma serve --worker           # run as worker node (shard only)
    emma plan                     # show shard plan without starting
    emma download                 # download model weights for this node's shard
"""

import asyncio
import click

from emma.shard import DEFAULT_NODES, plan_shards, NodeSpec

MODEL_ID = "google/gemma-3-27b-it"  # MLX-compatible Gemma
TOTAL_LAYERS = 58  # Gemma 4 31B transformer layers


@click.group()
def main():
    """emma — distributed Gemma inference across Apple Silicon."""
    pass


@main.command()
def plan():
    """Show the shard plan for the current cluster."""
    assignments = plan_shards(DEFAULT_NODES, TOTAL_LAYERS)
    total = 0
    for a in assignments:
        n = a.layer_end - a.layer_start
        total += n
        flags = []
        if a.has_embed:
            flags.append("embed")
        if a.has_head:
            flags.append("head+norm")
        flag_str = f" [{', '.join(flags)}]" if flags else ""
        click.echo(
            f"  {a.node.name} ({a.node.memory_gb}GB) → "
            f"layers {a.layer_start:2d}-{a.layer_end - 1:2d} "
            f"({n} layers){flag_str}"
        )
    click.echo(f"\n  Total: {total} layers across {len(assignments)} nodes")


@main.command()
@click.option("--head", is_flag=True, help="Run as head node (API + shard)")
@click.option("--worker", is_flag=True, help="Run as worker node (shard only)")
@click.option("--port", default=5577, help="Shard listen port")
@click.option("--api-port", default=8080, help="API port (head only)")
@click.option("--nodes", default=6, help="Expected number of nodes")
@click.option("--model", default=MODEL_ID, help="HuggingFace model ID")
def serve(head, worker, port, api_port, nodes, model):
    """Start the inference pipeline."""
    from emma.discover import EmmaDiscovery

    async def run():
        discovery = EmmaDiscovery()

        if head or (not head and not worker):
            click.echo(f"[emma] Waiting for {nodes} nodes...")
            discovered = await discovery.wait_for_nodes(nodes)
            click.echo(f"[emma] Found {len(discovered)} nodes:")
            for n in discovered:
                click.echo(f"  {n.name} ({n.memory_gb}GB) @ {n.host}")

            assignments = plan_shards(discovered, TOTAL_LAYERS)
            click.echo("\n[emma] Shard plan:")
            for a in assignments:
                n = a.layer_end - a.layer_start
                click.echo(f"  {a.node.name} → layers {a.layer_start}-{a.layer_end - 1} ({n})")

            # TODO: signal each worker its assignment, start pipeline, run API
            click.echo(f"\n[emma] API would start on :{api_port}")
        else:
            click.echo(f"[emma] Worker mode — registering on network")
            import socket
            hostname = socket.gethostname()
            # TODO: detect memory automatically
            me = NodeSpec(hostname, "0.0.0.0", 16, port)
            discovery.register(me)
            click.echo(f"[emma] Registered as {hostname}, waiting for assignments...")
            # Block until killed
            await asyncio.Event().wait()

    asyncio.run(run())


@main.command()
def download():
    """Download model weights (full model, shard extraction is local)."""
    from huggingface_hub import snapshot_download
    click.echo(f"[emma] Downloading {MODEL_ID}...")
    path = snapshot_download(MODEL_ID)
    click.echo(f"[emma] Model cached at {path}")


if __name__ == "__main__":
    main()
