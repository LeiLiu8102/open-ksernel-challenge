#!/bin/sh
# Who holds the shared H100 right now: GPU lock owner, GPU processes, memory, workspaces.
host="${OKC_H100:-lei1liu@89.169.109.237}"
identity="${OKC_H100_IDENTITY:-}"
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd) || exit 2
ssh_run() {
  if [ -n "$identity" ]; then
    ssh -i "$identity" -o IdentitiesOnly=yes -o BatchMode=yes -o LogLevel=ERROR "$@"
  else
    ssh -o BatchMode=yes -o LogLevel=ERROR "$@"
  fi
}
lock_status=$(ssh_run "$host" python3 - --status < "$script_dir/gpu_lock.py")
lock_status_code=$?
if [ "$lock_status_code" -ne 0 ]; then
  exit "$lock_status_code"
fi
printf "%s\n" "$lock_status"
ssh_run "$host" '
gpu_status=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader)
gpu_status_code=$?
if [ "$gpu_status_code" -ne 0 ]; then
  echo "GPU status query failed (nvidia-smi exit $gpu_status_code)" >&2
  exit "$gpu_status_code"
fi
if [ -n "$gpu_status" ]; then
  printf "%s\n" "$gpu_status"
fi
compute_apps=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader)
compute_apps_code=$?
if [ "$compute_apps_code" -ne 0 ]; then
  echo "GPU process query failed (nvidia-smi exit $compute_apps_code)" >&2
  exit "$compute_apps_code"
fi
if [ -n "$compute_apps" ]; then
  printf "%s\n" "$compute_apps" | while IFS=, read pid mem; do
    echo "  pid $pid ($mem): $(ps -o args= -p $pid | cut -c1-120)"
  done
fi
echo "workspaces: $(ls ~/okc-ws 2>/dev/null | tr "\n" " ")"'
