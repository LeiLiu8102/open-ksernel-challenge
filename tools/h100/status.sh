#!/bin/sh
# Who holds the shared H100 right now: GPU lock owner, GPU processes, memory, workspaces.
host="${OKC_H100:-lei1liu@89.169.109.237}"
ssh -o BatchMode=yes -o LogLevel=ERROR "$host" '
echo "lock owner: $(cat /tmp/okc_gpu.owner 2>/dev/null || echo none) (stale if no process below)"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | while IFS=, read pid mem; do
  echo "  pid $pid ($mem): $(ps -o args= -p $pid | cut -c1-120)"
done
echo "workspaces: $(ls ~/okc-ws 2>/dev/null | tr "\n" " ")"'
