"""
emma CLI — distributed Gemma 4 31B inference across Apple Silicon.

Usage:
    emma plan                     # show shard plan
    emma head                     # run head node (API + shard + pipeline driver)
    emma worker --node node-1     # run worker node
    emma download                 # pre-download model
"""

import asyncio
import click

from emma.shard import DEFAULT_NODES, TOTAL_LAYERS, MODEL_ID, plan_shards


@click.group()
def main():
    """emma — distributed Gemma 4 31B inference across Apple Silicon."""
    pass


@main.command()
def plan():
    """Show the shard plan for the cluster."""
    assignments = plan_shards(DEFAULT_NODES, TOTAL_LAYERS)
    click.echo(f"\n  Model: {MODEL_ID}")
    click.echo(f"  Layers: {TOTAL_LAYERS}\n")
    total = 0
    for a in assignments:
        n = a.n_layers
        total += n
        flags = []
        if a.has_embed:
            flags.append("embed")
        if a.has_head:
            flags.append("head+norm")
        flag_str = f"  [{', '.join(flags)}]" if flags else ""
        click.echo(
            f"  {a.node.name:8s} ({a.node.memory_gb:2d}GB)  "
            f"layers {a.layer_start:2d}-{a.layer_end - 1:2d}  "
            f"({n:2d} layers){flag_str}"
        )
    click.echo(f"\n  Total: {total} layers across {len(assignments)} nodes")


@main.command()
@click.option("--api-port", default=8080, help="API port")
@click.option("--pipe-port", default=5577, help="Pipeline listen port")
def head(api_port, pipe_port):
    """Run as head node — API server + first shard + pipeline driver."""
    from emma.model import GemmaShard
    from emma.head import PipelineDriver, run_api

    assignments = plan_shards(DEFAULT_NODES, TOTAL_LAYERS)
    my_assignment = assignments[0]
    next_assignment = assignments[1]

    click.echo(f"[emma] Head node: layers {my_assignment.layer_start}-{my_assignment.layer_end - 1}")

    shard = GemmaShard(my_assignment)
    shard.load()

    driver = PipelineDriver(
        shard=shard,
        assignment=my_assignment,
        next_host=next_assignment.node.host,
        next_port=next_assignment.node.port,
        return_port=pipe_port + 1,
    )

    async def run():
        await driver.start_return_listener()
        await run_api(driver, api_port)
        click.echo(f"[emma] Pipeline ready. API on :{api_port}")
        await asyncio.Event().wait()

    asyncio.run(run())


@main.command()
@click.option("--node", required=True, help="This node's name (e.g. node-1)")
@click.option("--port", default=5577, help="Pipeline listen port")
def worker(node, port):
    """Run as worker node — load shard and serve pipeline."""
    from emma.model import GemmaShard
    from emma.node import PipelineNode

    assignments = plan_shards(DEFAULT_NODES, TOTAL_LAYERS)

    my_idx = None
    for i, a in enumerate(assignments):
        if a.node.name == node:
            my_idx = i
            break

    if my_idx is None:
        click.echo(f"[emma] Error: node '{node}' not found in cluster")
        return

    my_assignment = assignments[my_idx]
    my_assignment.node.port = port

    next_host = None
    next_port = None
    head_host = None
    head_port = None

    if my_idx < len(assignments) - 1:
        nxt = assignments[my_idx + 1]
        next_host = nxt.node.host
        next_port = nxt.node.port
    else:
        head_host = assignments[0].node.host
        head_port = assignments[0].node.port

    click.echo(f"[emma] Worker {node}: layers {my_assignment.layer_start}-{my_assignment.layer_end - 1}")

    shard = GemmaShard(my_assignment)
    shard.load()

    if next_host:
        click.echo(f"[emma] Next: {next_host}:{next_port}")
    else:
        click.echo(f"[emma] Last node — returns to {head_host}:{head_port}")

    pipeline_node = PipelineNode(
        shard=shard,
        assignment=my_assignment,
        next_host=next_host,
        next_port=next_port,
        head_host=head_host,
        head_port=head_port,
    )

    click.echo(f"[emma] Starting TCP server on :{port}...")
    asyncio.run(pipeline_node.serve())


@main.command()
def download():
    """Pre-download model weights from HuggingFace."""
    from huggingface_hub import snapshot_download
    click.echo(f"[emma] Downloading {MODEL_ID}...")
    path = snapshot_download(MODEL_ID)
    click.echo(f"[emma] Cached at {path}")


if __name__ == "__main__":
    main()
