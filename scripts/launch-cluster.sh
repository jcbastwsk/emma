#!/bin/bash
# Launch the full emma cluster.
# Run from node-1 (homebase).

set -e

SSH_KEY=~/.ssh/emma_cluster
EMMA_DIR="~/emma"

echo "[emma] Starting workers..."

# Workers (reverse order so pipeline is ready when head starts)
ssh -i $SSH_KEY node-5 "cd $EMMA_DIR && nohup ~/.local/bin/uv run emma worker --node node-5 > /tmp/emma-worker.log 2>&1 &" &
ssh -i $SSH_KEY node-4 "cd $EMMA_DIR && nohup ~/.local/bin/uv run emma worker --node node-4 > /tmp/emma-worker.log 2>&1 &" &
ssh -i $SSH_KEY node-3 "cd $EMMA_DIR && nohup ~/.local/bin/uv run emma worker --node node-3 > /tmp/emma-worker.log 2>&1 &" &
ssh -i $SSH_KEY node-2 "cd $EMMA_DIR && nohup ~/.local/bin/uv run emma worker --node node-2 > /tmp/emma-worker.log 2>&1 &" &

# node-1 (this machine)
cd ~/Projects/emma
nohup uv run emma worker --node node-1 > /tmp/emma-worker.log 2>&1 &

echo "[emma] Workers launching on nodes 1-5..."
echo "[emma] Model loading takes ~2-5 min per node (Gemma 31B layer extraction)..."

# Head node (node-0) — start simultaneously, will wait for workers
echo "[emma] Starting head on node-0..."
ssh -i $SSH_KEY node-0 "cd $EMMA_DIR && nohup ~/.local/bin/uv run emma head > /tmp/emma-head.log 2>&1 &"

echo ""
echo "[emma] Cluster launching! All nodes loading model shards..."
echo "[emma] API will be at http://192.168.254.75:8080/v1/chat/completions"
echo ""
echo "Monitor:"
echo "  node-0 (head): ssh node-0 'tail -f /tmp/emma-head.log'"
echo "  node-N (worker): ssh node-N 'tail -f /tmp/emma-worker.log'"
echo ""
echo "Status: bash scripts/status-cluster.sh"
