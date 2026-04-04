#!/bin/bash
# Check status of all emma processes across the cluster.

SSH_KEY=~/.ssh/emma_cluster

echo "[emma] Cluster status:"
echo ""

for h in node-0 node-1 node-2 node-3 node-4 node-5; do
  if [ "$h" = "node-1" ]; then
    PID=$(pgrep -f 'emma (worker|head)' 2>/dev/null | head -1)
    LOG="/tmp/emma-worker.log"
  else
    PID=$(ssh -i $SSH_KEY $h "pgrep -f 'emma (worker|head)' 2>/dev/null | head -1" 2>/dev/null)
    LOG=$(ssh -i $SSH_KEY $h "ls /tmp/emma-head.log /tmp/emma-worker.log 2>/dev/null | head -1" 2>/dev/null)
  fi

  if [ -n "$PID" ]; then
    echo "  $h: RUNNING (pid $PID)"
    if [ "$h" = "node-1" ]; then
      tail -1 $LOG 2>/dev/null | sed 's/^/    /'
    else
      ssh -i $SSH_KEY $h "tail -1 $LOG 2>/dev/null" | sed 's/^/    /'
    fi
  else
    echo "  $h: STOPPED"
  fi
done

echo ""
echo "API: curl -s http://node-0.local:8080/health"
