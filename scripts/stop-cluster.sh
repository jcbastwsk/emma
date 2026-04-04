#!/bin/bash
# Stop all emma processes across the cluster.

SSH_KEY=~/.ssh/emma_cluster

echo "[emma] Stopping cluster..."

for h in node-0 node-2 node-3 node-4 node-5; do
  echo -n "  $h: "
  ssh -i $SSH_KEY $h "pkill -f 'emma (worker|head)' 2>/dev/null && echo stopped || echo not running"
done

echo -n "  node-1: "
pkill -f 'emma (worker|head)' 2>/dev/null && echo stopped || echo not running

echo "[emma] Cluster stopped."
