#!/bin/sh
# Run a command on the rented H100 inside this workspace's own copy of the repo.
#
#   OKC_WS=bf16 tools/h100/run.sh --lock python tools/h100/bench.py muse_bf16_proj --scored
#   OKC_WS=bf16 tools/h100/run.sh --lock python muse_bf16_proj/dev/my_probe.py
#   OKC_H100_IDENTITY="$HOME/.ssh/nebius_personal" OKC_WS=bf16 tools/h100/run.sh ...
#
# OKC_WS is required and names the globally unique workspace for one problem/agent. Each is a separate
# remote directory ~/okc-ws/$OKC_WS, mirrored from this checkout with --delete on every call, so
# workspaces never see each other's in-progress files and stale files never linger. Calls from this
# machine that resolve to the same SSH endpoint/workspace are serialized across mirror, run and copy-back.
# --lock runs the command under the shared GPU lock (/tmp/okc_gpu.lock) and sets OKC_GPU_LOCKED=1, so
# scripts using tools/h100/gpu_lock.py (bench.py does) don't try to take it again. It is required
# for every command that can touch CUDA; inner locks are defense in depth only.
# The node is preemptible: write result files under h100_out/ (repo-relative); they are copied back
# to h100_out/$OKC_WS/ here after every command (git-ignored). Record results in EXPERIMENTS.md.
host="${OKC_H100:-lei1liu@195.242.10.14}"
identity="${OKC_H100_IDENTITY:-}"
if [ "${OKC_WS+x}" != x ]; then
    echo "OKC_WS is required; use a globally unique workspace name" >&2
    exit 2
fi
ws="$OKC_WS"
repo="$(cd "$(dirname "$0")/../.." && pwd)"
case "$ws" in
    ""|"."|".."|*[!A-Za-z0-9._-]*)
        echo "OKC_WS must contain only letters, digits, dot, underscore or hyphen" >&2
        exit 2
        ;;
esac
# rsync --delete and the result copy-back are not safe when two local callers
# target the same remote workspace. Hold a per-host/workspace lock around this
# entire script. Only a verified inherited lock descriptor may bypass the
# wrapper; stale/exported environment markers are deliberately ignored.
if ! python3 "$repo/tools/h100/workspace_lock.py" --verify-child "$host" "$ws"; then
    exec python3 "$repo/tools/h100/workspace_lock.py" "$host" "$ws" "$0" "$@"
fi
out_root="$repo/h100_out"
if [ -L "$out_root" ]; then
    echo "refusing symlinked local output root: $out_root" >&2
    exit 2
fi
mkdir -p "$out_root" || exit 1
local_out="$out_root/$ws"
if [ -L "$local_out" ]; then
    echo "refusing symlinked local workspace output: $local_out" >&2
    exit 2
fi
mkdir -p "$local_out" || exit 1
locked=0
if [ "$1" = "--lock" ]; then
    locked=1
    shift
fi
[ "$#" -gt 0 ] || { echo "usage: $0 [--lock] COMMAND [ARG ...]" >&2; exit 2; }
run_id="${OKC_RUN_ID:-}"
case "$run_id" in
    *[!A-Za-z0-9._-]*) echo 'invalid OKC_RUN_ID' >&2; exit 2 ;;
esac
stage() {
    [ -n "$run_id" ] || return 0
    python3 "$repo/tools/h100/probe_events.py" "$1" --run-id "$run_id"
}
# Preserve argument boundaries across the SSH shell. This matters for Python
# `-c`, benchmark --case values, and `bash -lc` commands containing spaces.
command_quoted="$(python3 -c 'import shlex, sys; print(" ".join(shlex.quote(x) for x in sys.argv[1:]))' "$@")" || exit 2
if [ "$locked" -eq 1 ]; then
    command_quoted="python tools/h100/lock_run.py $ws $command_quoted"
fi
if [ -n "$run_id" ]; then
    command_quoted="env OKC_RUN_ID=$run_id $command_quoted"
fi
ssh_run() {
    if [ -n "$identity" ]; then
        ssh -i "$identity" -o IdentitiesOnly=yes -o BatchMode=yes -o LogLevel=ERROR "$@"
    else
        ssh -o BatchMode=yes -o LogLevel=ERROR "$@"
    fi
}
if [ -n "$identity" ]; then
    rsync_ssh="ssh -i \"$identity\" -o IdentitiesOnly=yes -o LogLevel=ERROR"
else
    rsync_ssh="ssh -o LogLevel=ERROR"
fi
# Every rsync server starts from an already-open, physically validated target
# directory and receives only a relative path. Even if the named workspace is
# replaced after validation, --delete remains confined to that directory fd.
rsync_path="set -eu;
    home_root=\$(cd ~ && pwd -P);
    if [ -L ~/okc-ws ]; then exit 2; fi;
    base=\$(cd \"\$home_root/okc-ws\" && pwd -P);
    if [ \"\$base\" != \"\$home_root/okc-ws\" ]; then exit 2; fi;
    target=\"\$base/$ws\";
    if [ -L \"\$target\" ]; then exit 2; fi;
    cd \"\$target\";
    resolved=\$(pwd -P);
    if [ \"\$resolved\" != \"\$target\" ]; then exit 2; fi;
    exec rsync"
download_rsync_path="set -eu;
    home_root=\$(cd ~ && pwd -P);
    if [ -L ~/okc-ws ]; then exit 2; fi;
    base=\$(cd \"\$home_root/okc-ws\" && pwd -P);
    if [ \"\$base\" != \"\$home_root/okc-ws\" ]; then exit 2; fi;
    target=\"\$base/$ws\";
    if [ -L \"\$target\" ]; then exit 2; fi;
    cd \"\$target\";
    workspace=\$(pwd -P);
    if [ \"\$workspace\" != \"\$target\" ]; then exit 2; fi;
    if [ -L h100_out ]; then exit 2; fi;
    cd h100_out;
    output=\$(pwd -P);
    if [ \"\$output\" != \"\$workspace/h100_out\" ]; then exit 2; fi;
    exec rsync"
# Reject a pre-existing workspace symlink and require the physical directory
# to be this exact workspace before handing it to rsync --delete.
stage syncing || exit 2
ssh_run "$host" "set -eu
    home_root=\$(cd ~ && pwd -P)
    if [ -L ~/okc-ws ]; then
        echo 'refusing symlinked remote workspace root' >&2
        exit 2
    fi
    mkdir -p \"\$home_root/okc-ws\"
    base=\$(cd \"\$home_root/okc-ws\" && pwd -P)
    if [ \"\$base\" != \"\$home_root/okc-ws\" ]; then
        echo 'remote workspace root escaped home' >&2
        exit 2
    fi
    target=\"\$base/$ws\"
    if [ -L \"\$target\" ]; then
        echo 'refusing symlinked remote workspace' >&2
        exit 2
    fi
    mkdir -p \"\$target\"
    cd \"\$target\"
    resolved=\$(pwd -P)
    if [ \"\$resolved\" != \"\$target\" ]; then
        echo 'remote workspace resolved to a different target' >&2
        exit 2
    fi
    if [ -L h100_out ]; then
        echo 'refusing symlinked remote output directory' >&2
        exit 2
    fi
    mkdir -p h100_out
    output=\$(cd h100_out && pwd -P)
    if [ \"\$output\" != \"\$resolved/h100_out\" ]; then
        echo 'remote output directory escaped workspace' >&2
        exit 2
    fi" || exit 1
rsync -az --delete --exclude .git --exclude profiles --exclude __pycache__ --exclude h100_out \
    --rsync-path="$rsync_path" -e "$rsync_ssh" "$repo/" "$host:./" || exit 1
ssh_run "$host" "set -eu
    home_root=\$(cd ~ && pwd -P)
    if [ -L ~/okc-ws ]; then exit 2; fi
    base=\$(cd \"\$home_root/okc-ws\" && pwd -P)
    if [ \"\$base\" != \"\$home_root/okc-ws\" ]; then exit 2; fi
    target=\"\$base/$ws\"
    if [ -L \"\$target\" ]; then exit 2; fi
    cd \"\$target\"
    resolved=\$(pwd -P)
    if [ \"\$resolved\" != \"\$target\" ]; then exit 2; fi
    if [ -L h100_out ]; then exit 2; fi
    output=\$(cd h100_out && pwd -P)
    if [ "\$output" != "\$resolved/h100_out" ]; then exit 2; fi
    . ~/okc-venv/bin/activate
    exec $command_quoted"
status=$?
stage copying_back
(
    if [ -L "$local_out" ]; then exit 2; fi
    cd "$local_out" || exit 2
    resolved_local_out="$(pwd -P)"
    if [ "$resolved_local_out" != "$local_out" ]; then exit 2; fi
    rsync -az --rsync-path="$download_rsync_path" -e "$rsync_ssh" "$host:./" ./ 2>/dev/null
)
copy_status=$?
if [ "$copy_status" -ne 0 ]; then
    echo "failed to copy H100 results back into $local_out" >&2
    if [ "$status" -eq 0 ]; then
        # A successful kernel run without its requested artifacts is not a
        # successful workflow run.
        exit "$copy_status"
    fi
fi
exit "$status"
