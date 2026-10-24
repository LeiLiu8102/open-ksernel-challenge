#!/usr/bin/env python3
"""CPU-only regression tests for the local/remote H100 workflow wrappers."""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[2]
H100_DIR = REPO_ROOT / "tools" / "h100"
RUN_SH = H100_DIR / "run.sh"
STATUS_SH = H100_DIR / "status.sh"


LOCK_RUN_HARNESS = r"""
import importlib.util
from pathlib import Path
import sys

h100_dir = Path(sys.argv[1])
lock_path, owner_path, child_code = sys.argv[2:5]
child_args = sys.argv[5:]

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

gpu_lock = load("gpu_lock", h100_dir / "gpu_lock.py")
gpu_lock.LOCK_PATH = lock_path
gpu_lock.OWNER_PATH = owner_path
lock_run = load("h100_lock_run_test", h100_dir / "lock_run.py")
sys.argv = [
    str(h100_dir / "lock_run.py"),
    "unittest",
    sys.executable,
    "-c",
    child_code,
    *child_args,
]
raise SystemExit(lock_run.main())
"""


WORKSPACE_LOCK_HARNESS = r"""
import importlib.util
from pathlib import Path
import sys

h100_dir = Path(sys.argv[1])
temp_dir, host, workspace, child_code = sys.argv[2:6]
child_args = sys.argv[6:]

spec = importlib.util.spec_from_file_location(
    "h100_workspace_lock_test", h100_dir / "workspace_lock.py"
)
workspace_lock = importlib.util.module_from_spec(spec)
spec.loader.exec_module(workspace_lock)
workspace_lock.tempfile.gettempdir = lambda: temp_dir
sys.argv = [
    str(h100_dir / "workspace_lock.py"),
    host,
    workspace,
    sys.executable,
    "-c",
    child_code,
    *child_args,
]
raise SystemExit(workspace_lock.main())
"""


SLEEPING_CHILD = r"""
import os
from pathlib import Path
import sys
import time

Path(sys.argv[1]).write_text(str(os.getpid()), encoding="utf-8")
time.sleep(30)
"""


SERIALIZED_CHILD = r"""
from pathlib import Path
import sys
import time

started = Path(sys.argv[1])
release = Path(sys.argv[2])
started.write_text("started", encoding="utf-8")
deadline = time.monotonic() + 5
while not release.exists():
    if time.monotonic() >= deadline:
        raise SystemExit(3)
    time.sleep(0.01)
"""


def _load_source(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _wait_for(predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if predicate():
                return True
        except (FileNotFoundError, ValueError):
            pass
        time.sleep(0.01)
    return False


def _lock_is_available(path: Path) -> bool:
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(fd, fcntl.LOCK_UN)
        return True
    finally:
        os.close(fd)


def _workspace_lock_path(
    temp_dir: Path,
    host: str,
    workspace: str,
    env: dict[str, str] | None = None,
) -> Path:
    result = subprocess.run(
        ["ssh", "-G", host],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    settings = {}
    for line in result.stdout.splitlines():
        key_name, separator, value = line.partition(" ")
        if separator and key_name in {"user", "hostname", "port"} and key_name not in settings:
            settings[key_name] = value.strip()
    endpoint = f"{settings['user']}@{settings['hostname'].casefold()}:{settings['port']}"
    key = hashlib.sha256(f"{endpoint}\0{workspace}".encode()).hexdigest()[:20]
    return temp_dir / f"okc-h100-workspace-{key}.lock"


def _terminate_process_group(pid: int | None) -> None:
    if pid is None:
        return
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return


def _stop_wrapper(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=1)


def _spawn_lock_run(lock_path: Path, owner_path: Path, ready_path: Path) -> subprocess.Popen:
    return subprocess.Popen(
        [
            sys.executable,
            "-c",
            LOCK_RUN_HARNESS,
            str(H100_DIR),
            str(lock_path),
            str(owner_path),
            SLEEPING_CHILD,
            str(ready_path),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _spawn_workspace_lock(
    temp_dir: Path,
    host: str,
    workspace: str,
    child_code: str,
    *child_args: Path,
    env: dict[str, str] | None = None,
) -> subprocess.Popen:
    return subprocess.Popen(
        [
            sys.executable,
            "-c",
            WORKSPACE_LOCK_HARNESS,
            str(H100_DIR),
            str(temp_dir),
            host,
            workspace,
            child_code,
            *(str(arg) for arg in child_args),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )


def _write_status_ssh(fake_bin: Path) -> Path:
    """Create an ssh stand-in that executes the streamed lock probe locally."""
    fake_ssh = fake_bin / "ssh"
    fake_ssh.write_text(
        "#!/bin/sh\n"
        "case \" $* \" in\n"
        "  *\" python3 - --status \"*)\n"
        "    exec \"$STATUS_PYTHON\" - --status \"$STATUS_LOCK\" \"$STATUS_OWNER\";;\n"
        "esac\n"
        "for arg do remote_command=$arg; done\n"
        "/bin/sh -c \"$remote_command\"\n",
        encoding="utf-8",
    )
    fake_ssh.chmod(0o755)
    return fake_ssh


class RunShValidationTests(unittest.TestCase):
    def test_every_remote_stage_requires_the_exact_workspace_target(self):
        source = RUN_SH.read_text(encoding="utf-8")
        self.assertEqual(
            source.count(r'if [ \"\$resolved\" != \"\$target\" ]'),
            3,
            "setup, upload, and execution must reject a sibling workspace",
        )
        self.assertEqual(
            source.count(r'if [ \"\$workspace\" != \"\$target\" ]'),
            1,
            "download must reject a sibling workspace",
        )
        self.assertIn(r'if [ \"\$output\" != \"\$workspace/h100_out\" ]', source)
        self.assertIn('if [ "$resolved_local_out" != "$local_out" ]', source)

    def test_copyback_failure_makes_successful_remote_run_fail(self):
        with tempfile.TemporaryDirectory(prefix="okc-run-copyback-") as temp:
            temp_dir = Path(temp)
            fake_bin = temp_dir / "bin"
            fake_bin.mkdir()
            fake_ssh = fake_bin / "ssh"
            fake_ssh.write_text(
                "#!/bin/sh\n"
                "if [ \"$1\" = -G ]; then\n"
                "  echo 'user unittest'; echo 'hostname copyback'; echo 'port 22'; exit 0\n"
                "fi\n"
                "exit 0\n",
                encoding="utf-8",
            )
            fake_ssh.chmod(0o755)
            rsync_count = temp_dir / "rsync-count"
            fake_rsync = fake_bin / "rsync"
            fake_rsync.write_text(
                "#!/bin/sh\n"
                "count=0\n"
                "[ ! -f \"$RSYNC_COUNT\" ] || count=$(cat \"$RSYNC_COUNT\")\n"
                "count=$((count + 1))\n"
                "echo \"$count\" > \"$RSYNC_COUNT\"\n"
                "[ \"$count\" -eq 1 ]\n",
                encoding="utf-8",
            )
            fake_rsync.chmod(0o755)
            workspace = f"copyback-{os.getpid()}-{time.time_ns()}"
            local_out = REPO_ROOT / "h100_out" / workspace
            env = os.environ.copy()
            env.update({
                "OKC_H100": "unittest@copyback",
                "OKC_WS": workspace,
                "PATH": f"{fake_bin}{os.pathsep}{env.get('PATH', '')}",
                "RSYNC_COUNT": str(rsync_count),
            })
            try:
                completed = subprocess.run(
                    ["/bin/sh", str(RUN_SH), "true"],
                    cwd=REPO_ROOT,
                    env=env,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=3,
                    check=False,
                )
                self.assertNotEqual(completed.returncode, 0)
                self.assertIn("failed to copy H100 results", completed.stderr)
                self.assertEqual(rsync_count.read_text(encoding="utf-8").strip(), "2")
            finally:
                shutil.rmtree(local_out, ignore_errors=True)

    def test_stale_workspace_marker_cannot_bypass_lifecycle_lock(self):
        with tempfile.TemporaryDirectory(prefix="okc-run-stale-marker-") as temp:
            temp_dir = Path(temp)
            fake_bin = temp_dir / "bin"
            fake_bin.mkdir()
            network_marker = temp_dir / "network-command-ran"
            sentinel = "#!/bin/sh\n: > \"$NETWORK_MARKER\"\nexit 97\n"
            for command in ("ssh", "rsync"):
                executable = fake_bin / command
                executable.write_text(sentinel, encoding="utf-8")
                executable.chmod(0o755)

            host = f"unittest-stale-{os.getpid()}-{time.time_ns()}"
            workspace = "stale-marker"
            env = os.environ.copy()
            env.update({
                    "NETWORK_MARKER": str(network_marker),
                    "OKC_H100": host,
                    "OKC_WS": workspace,
                    "OKC_WORKSPACE_LOCKED": "1",
                    "PATH": f"{fake_bin}{os.pathsep}{env.get('PATH', '')}",
            })
            ssh_helper = fake_bin / "ssh"
            ssh_helper.write_text(
                "#!/bin/sh\n"
                "if [ \"$1\" = -G ]; then\n"
                "  echo 'user unittest'; echo \"hostname $2\"; echo 'port 22'; exit 0\n"
                "fi\n"
                ": > \"$NETWORK_MARKER\"\nexit 97\n",
                encoding="utf-8",
            )
            ssh_helper.chmod(0o755)
            lock_path = _workspace_lock_path(
                Path(tempfile.gettempdir()), host, workspace, env=env
            )
            lock_fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
            process = None
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                process = subprocess.Popen(
                    ["/bin/sh", str(RUN_SH), "true"],
                    cwd=REPO_ROOT,
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                time.sleep(0.2)
                self.assertIsNone(process.poll(), "run.sh did not wait for the real lock")
                self.assertFalse(network_marker.exists(), "stale marker reached the network")
            finally:
                if process is not None:
                    _stop_wrapper(process)
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
                os.close(lock_fd)
                lock_path.unlink(missing_ok=True)

    def test_unsafe_workspace_names_are_rejected_before_network(self):
        with tempfile.TemporaryDirectory(prefix="okc-run-validation-") as temp:
            temp_dir = Path(temp)
            fake_bin = temp_dir / "bin"
            fake_bin.mkdir()
            network_marker = temp_dir / "network-command-ran"
            sentinel = "#!/bin/sh\n: > \"$NETWORK_MARKER\"\nexit 97\n"
            for command in ("ssh", "rsync"):
                executable = fake_bin / command
                executable.write_text(sentinel, encoding="utf-8")
                executable.chmod(0o755)

            env = os.environ.copy()
            env.update(
                {
                    "NETWORK_MARKER": str(network_marker),
                    "OKC_H100": "unittest@invalid",
                    "OKC_WORKSPACE_LOCKED": "1",
                    "PATH": f"{fake_bin}{os.pathsep}{env.get('PATH', '')}",
                    "TMPDIR": str(temp_dir),
                }
            )

            for workspace in ("", ".", "..", "nested/name"):
                with self.subTest(workspace=workspace):
                    network_marker.unlink(missing_ok=True)
                    env["OKC_WS"] = workspace
                    completed = subprocess.run(
                        ["/bin/sh", str(RUN_SH), "true"],
                        cwd=REPO_ROOT,
                        env=env,
                        text=True,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        timeout=2,
                        check=False,
                    )
                    self.assertEqual(completed.returncode, 2, completed.stderr)
                    self.assertIn("OKC_WS", completed.stderr)
                    self.assertFalse(
                        network_marker.exists(),
                        f"network helper ran for invalid OKC_WS={workspace!r}",
                    )

            network_marker.unlink(missing_ok=True)
            env.pop("OKC_WS", None)
            completed = subprocess.run(
                ["/bin/sh", str(RUN_SH), "true"],
                cwd=REPO_ROOT,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=2,
                check=False,
            )
            self.assertEqual(completed.returncode, 2, completed.stderr)
            self.assertIn("OKC_WS is required", completed.stderr)
            self.assertFalse(network_marker.exists())

    def test_setup_rejects_target_replaced_after_symlink_check(self):
        with tempfile.TemporaryDirectory(prefix="okc-run-target-race-") as temp:
            temp_dir = Path(temp)
            fake_bin = temp_dir / "bin"
            fake_bin.mkdir()
            remote_home = temp_dir / "remote-home"
            remote_home.mkdir()
            sibling = remote_home / "okc-ws" / "sibling"
            sibling.mkdir(parents=True)
            workspace = f"target-race-{os.getpid()}-{time.time_ns()}"
            attack_target = Path(os.path.realpath(remote_home)) / "okc-ws" / workspace
            rsync_marker = temp_dir / "rsync-ran"

            fake_ssh = fake_bin / "ssh"
            fake_ssh.write_text(
                "#!/bin/sh\n"
                "if [ \"$1\" = -G ]; then\n"
                "  echo 'user unittest'; echo 'hostname target-race'; echo 'port 22'; exit 0\n"
                "fi\n"
                "for arg do remote_command=$arg; done\n"
                "HOME=$FAKE_REMOTE_HOME PATH=$REMOTE_PATH /bin/sh -c \"$remote_command\"\n",
                encoding="utf-8",
            )
            fake_ssh.chmod(0o755)
            fake_mkdir = fake_bin / "mkdir"
            fake_mkdir.write_text(
                "#!/bin/sh\n"
                "/bin/mkdir \"$@\" || exit $?\n"
                "for arg do last=$arg; done\n"
                "if [ \"$last\" = \"$ATTACK_TARGET\" ]; then\n"
                "  /bin/rmdir \"$ATTACK_TARGET\" || exit $?\n"
                "  /bin/ln -s \"$ATTACK_SIBLING\" \"$ATTACK_TARGET\" || exit $?\n"
                "fi\n",
                encoding="utf-8",
            )
            fake_mkdir.chmod(0o755)
            fake_rsync = fake_bin / "rsync"
            fake_rsync.write_text(
                "#!/bin/sh\n: > \"$RSYNC_MARKER\"\nexit 97\n",
                encoding="utf-8",
            )
            fake_rsync.chmod(0o755)

            local_out = REPO_ROOT / "h100_out" / workspace
            env = os.environ.copy()
            env.update({
                "ATTACK_SIBLING": str(sibling),
                "ATTACK_TARGET": str(attack_target),
                "FAKE_REMOTE_HOME": str(remote_home),
                "OKC_H100": "unittest@target-race",
                "OKC_WS": workspace,
                "PATH": f"{fake_bin}{os.pathsep}{env.get('PATH', '')}",
                "REMOTE_PATH": f"{fake_bin}{os.pathsep}{env.get('PATH', '')}",
                "RSYNC_MARKER": str(rsync_marker),
            })
            try:
                completed = subprocess.run(
                    ["/bin/sh", str(RUN_SH), "true"],
                    cwd=REPO_ROOT,
                    env=env,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=3,
                    check=False,
                )
                self.assertNotEqual(completed.returncode, 0)
                self.assertIn("different target", completed.stderr)
                self.assertFalse(rsync_marker.exists())
                self.assertFalse((sibling / "h100_out").exists())
            finally:
                shutil.rmtree(local_out, ignore_errors=True)

    def test_download_rejects_remote_output_replaced_by_symlink(self):
        with tempfile.TemporaryDirectory(prefix="okc-run-remote-output-race-") as temp:
            temp_dir = Path(temp)
            fake_bin = temp_dir / "bin"
            fake_bin.mkdir()
            remote_home = temp_dir / "remote-home"
            remote_home.mkdir()
            (remote_home / "okc-venv" / "bin").mkdir(parents=True)
            (remote_home / "okc-venv" / "bin" / "activate").write_text(
                ":\n", encoding="utf-8"
            )
            redirected = temp_dir / "redirected"
            redirected.mkdir()
            sentinel = redirected / "sentinel"
            sentinel.write_text("do not touch", encoding="utf-8")
            ssh_count = temp_dir / "ssh-count"
            rsync_count = temp_dir / "rsync-count"
            server_marker = temp_dir / "rsync-server-ran"
            workspace = f"remote-output-race-{os.getpid()}-{time.time_ns()}"

            fake_ssh = fake_bin / "ssh"
            fake_ssh.write_text(
                "#!/bin/sh\n"
                "if [ \"$1\" = -G ]; then\n"
                "  echo 'user unittest'; echo 'hostname remote-output'; echo 'port 22'; exit 0\n"
                "fi\n"
                "count=0\n"
                "[ ! -f \"$SSH_COUNT\" ] || count=$(cat \"$SSH_COUNT\")\n"
                "count=$((count + 1))\n"
                "echo \"$count\" > \"$SSH_COUNT\"\n"
                "for arg do remote_command=$arg; done\n"
                "HOME=$FAKE_REMOTE_HOME PATH=$REMOTE_PATH /bin/sh -c \"$remote_command\"\n"
                "status=$?\n"
                "if [ \"$count\" -eq 2 ]; then\n"
                "  output=\"$FAKE_REMOTE_HOME/okc-ws/$OKC_WS/h100_out\"\n"
                "  /bin/rmdir \"$output\" || exit $?\n"
                "  /bin/ln -s \"$REMOTE_REDIRECT\" \"$output\" || exit $?\n"
                "fi\n"
                "exit \"$status\"\n",
                encoding="utf-8",
            )
            fake_ssh.chmod(0o755)
            fake_rsync = fake_bin / "rsync"
            fake_rsync.write_text(
                "#!/bin/sh\n"
                "if [ \"$RSYNC_SERVER\" = 1 ]; then\n"
                "  : > \"$RSYNC_SERVER_MARKER\"\n"
                "  exit 0\n"
                "fi\n"
                "count=0\n"
                "[ ! -f \"$RSYNC_COUNT\" ] || count=$(cat \"$RSYNC_COUNT\")\n"
                "count=$((count + 1))\n"
                "echo \"$count\" > \"$RSYNC_COUNT\"\n"
                "if [ \"$count\" -eq 1 ]; then exit 0; fi\n"
                "for arg do\n"
                "  case \"$arg\" in --rsync-path=*) remote_path=$(printf '%s' \"$arg\" | cut -c 14-);; esac\n"
                "done\n"
                "RSYNC_SERVER=1 HOME=$FAKE_REMOTE_HOME PATH=$REMOTE_PATH "
                "/bin/sh -c \"$remote_path\"\n",
                encoding="utf-8",
            )
            fake_rsync.chmod(0o755)

            local_out = REPO_ROOT / "h100_out" / workspace
            env = os.environ.copy()
            env.update({
                "FAKE_REMOTE_HOME": str(remote_home),
                "OKC_H100": "unittest@remote-output",
                "OKC_WS": workspace,
                "PATH": f"{fake_bin}{os.pathsep}{env.get('PATH', '')}",
                "REMOTE_PATH": f"{fake_bin}{os.pathsep}{env.get('PATH', '')}",
                "REMOTE_REDIRECT": str(redirected),
                "RSYNC_COUNT": str(rsync_count),
                "RSYNC_SERVER_MARKER": str(server_marker),
                "SSH_COUNT": str(ssh_count),
            })
            try:
                completed = subprocess.run(
                    ["/bin/sh", str(RUN_SH), "true"],
                    cwd=REPO_ROOT,
                    env=env,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=3,
                    check=False,
                )
                self.assertNotEqual(completed.returncode, 0)
                self.assertIn("failed to copy H100 results", completed.stderr)
                self.assertEqual(rsync_count.read_text(encoding="utf-8").strip(), "2")
                self.assertFalse(server_marker.exists())
                self.assertEqual(sentinel.read_text(encoding="utf-8"), "do not touch")
            finally:
                shutil.rmtree(local_out, ignore_errors=True)

    def test_copyback_rejects_local_output_replaced_by_symlink(self):
        with tempfile.TemporaryDirectory(prefix="okc-run-local-output-race-") as temp:
            temp_dir = Path(temp)
            fake_bin = temp_dir / "bin"
            fake_bin.mkdir()
            remote_home = temp_dir / "remote-home"
            remote_home.mkdir()
            (remote_home / "okc-venv" / "bin").mkdir(parents=True)
            (remote_home / "okc-venv" / "bin" / "activate").write_text(
                ":\n", encoding="utf-8"
            )
            redirected = temp_dir / "redirected"
            redirected.mkdir()
            ssh_count = temp_dir / "ssh-count"
            rsync_count = temp_dir / "rsync-count"
            workspace = f"local-output-race-{os.getpid()}-{time.time_ns()}"
            local_out = REPO_ROOT / "h100_out" / workspace

            fake_ssh = fake_bin / "ssh"
            fake_ssh.write_text(
                "#!/bin/sh\n"
                "if [ \"$1\" = -G ]; then\n"
                "  echo 'user unittest'; echo 'hostname local-output'; echo 'port 22'; exit 0\n"
                "fi\n"
                "count=0\n"
                "[ ! -f \"$SSH_COUNT\" ] || count=$(cat \"$SSH_COUNT\")\n"
                "count=$((count + 1))\n"
                "echo \"$count\" > \"$SSH_COUNT\"\n"
                "for arg do remote_command=$arg; done\n"
                "HOME=$FAKE_REMOTE_HOME PATH=$REMOTE_PATH /bin/sh -c \"$remote_command\"\n"
                "status=$?\n"
                "if [ \"$count\" -eq 2 ]; then\n"
                "  /bin/rmdir \"$LOCAL_OUT\" || exit $?\n"
                "  /bin/ln -s \"$LOCAL_REDIRECT\" \"$LOCAL_OUT\" || exit $?\n"
                "fi\n"
                "exit \"$status\"\n",
                encoding="utf-8",
            )
            fake_ssh.chmod(0o755)
            fake_rsync = fake_bin / "rsync"
            fake_rsync.write_text(
                "#!/bin/sh\n"
                "count=0\n"
                "[ ! -f \"$RSYNC_COUNT\" ] || count=$(cat \"$RSYNC_COUNT\")\n"
                "count=$((count + 1))\n"
                "echo \"$count\" > \"$RSYNC_COUNT\"\n"
                "if [ \"$count\" -gt 1 ]; then : > copied-through-symlink; fi\n"
                "exit 0\n",
                encoding="utf-8",
            )
            fake_rsync.chmod(0o755)

            env = os.environ.copy()
            env.update({
                "FAKE_REMOTE_HOME": str(remote_home),
                "LOCAL_OUT": str(local_out),
                "LOCAL_REDIRECT": str(redirected),
                "OKC_H100": "unittest@local-output",
                "OKC_WS": workspace,
                "PATH": f"{fake_bin}{os.pathsep}{env.get('PATH', '')}",
                "REMOTE_PATH": f"{fake_bin}{os.pathsep}{env.get('PATH', '')}",
                "RSYNC_COUNT": str(rsync_count),
                "SSH_COUNT": str(ssh_count),
            })
            try:
                completed = subprocess.run(
                    ["/bin/sh", str(RUN_SH), "true"],
                    cwd=REPO_ROOT,
                    env=env,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=3,
                    check=False,
                )
                self.assertNotEqual(completed.returncode, 0)
                self.assertIn("failed to copy H100 results", completed.stderr)
                self.assertEqual(rsync_count.read_text(encoding="utf-8").strip(), "1")
                self.assertFalse((redirected / "copied-through-symlink").exists())
            finally:
                if local_out.is_symlink():
                    local_out.unlink()
                else:
                    shutil.rmtree(local_out, ignore_errors=True)

    def test_symlinked_remote_workspace_root_is_rejected_before_rsync(self):
        with tempfile.TemporaryDirectory(prefix="okc-run-remote-root-") as temp:
            temp_dir = Path(temp)
            fake_bin = temp_dir / "bin"
            fake_bin.mkdir()
            remote_home = temp_dir / "remote-home"
            redirected = temp_dir / "redirected"
            remote_home.mkdir()
            redirected.mkdir()
            (remote_home / "okc-ws").symlink_to(redirected, target_is_directory=True)
            rsync_marker = temp_dir / "rsync-ran"

            fake_ssh = fake_bin / "ssh"
            fake_ssh.write_text(
                "#!/bin/sh\n"
                "if [ \"$1\" = -G ]; then\n"
                "  echo 'user unittest'; echo 'hostname remote'; echo 'port 22'; exit 0\n"
                "fi\n"
                "for arg do remote_command=$arg; done\n"
                "HOME=$FAKE_REMOTE_HOME /bin/sh -c \"$remote_command\"\n",
                encoding="utf-8",
            )
            fake_ssh.chmod(0o755)
            fake_rsync = fake_bin / "rsync"
            fake_rsync.write_text("#!/bin/sh\n: > \"$RSYNC_MARKER\"\nexit 97\n", encoding="utf-8")
            fake_rsync.chmod(0o755)

            env = os.environ.copy()
            env.update({
                "FAKE_REMOTE_HOME": str(remote_home),
                "RSYNC_MARKER": str(rsync_marker),
                "OKC_H100": "unittest@remote",
                "OKC_WS": "safe",
                "OKC_WORKSPACE_LOCKED": "1",
                "PATH": f"{fake_bin}{os.pathsep}{env.get('PATH', '')}",
            })
            completed = subprocess.run(
                ["/bin/sh", str(RUN_SH), "true"],
                cwd=REPO_ROOT,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=2,
                check=False,
            )
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn("symlinked remote workspace root", completed.stderr)
            self.assertFalse(rsync_marker.exists())
            self.assertFalse((redirected / "safe").exists())


class GpuLockTests(unittest.TestCase):
    def test_gpu_lock_identity_validation_rejects_unsafe_files(self):
        gpu_lock = _load_source("h100_gpu_lock_identity", H100_DIR / "gpu_lock.py")
        with tempfile.TemporaryDirectory(prefix="okc-gpu-lock-identity-") as temp:
            temp_dir = Path(temp)
            regular = temp_dir / "regular.lock"
            regular.write_text("", encoding="utf-8")
            regular.chmod(0o600)
            fd = os.open(regular, os.O_RDWR)
            try:
                gpu_lock._validate_named_file(fd, str(regular), "test lock")

                regular.chmod(0o640)
                with self.assertRaisesRegex(RuntimeError, "group/other"):
                    gpu_lock._validate_named_file(fd, str(regular), "test lock")
                regular.chmod(0o600)

                with mock.patch.object(
                    gpu_lock.os, "geteuid", return_value=os.geteuid() + 1
                ), self.assertRaisesRegex(RuntimeError, "owned by uid"):
                    gpu_lock._validate_named_file(fd, str(regular), "test lock")

                replacement = temp_dir / "replacement.lock"
                replacement.write_text("", encoding="utf-8")
                replacement.chmod(0o600)
                os.replace(replacement, regular)
                with self.assertRaisesRegex(RuntimeError, "links|changed while opening"):
                    gpu_lock._validate_named_file(fd, str(regular), "test lock")
            finally:
                os.close(fd)

            victim = temp_dir / "victim"
            victim.write_text("keep", encoding="utf-8")
            hardlink = temp_dir / "hardlink.lock"
            os.link(victim, hardlink)
            hardlink_fd = os.open(hardlink, os.O_RDWR)
            try:
                with self.assertRaisesRegex(RuntimeError, "links"):
                    gpu_lock._validate_named_file(hardlink_fd, str(hardlink), "test lock")
            finally:
                os.close(hardlink_fd)

            fifo = temp_dir / "fifo.lock"
            os.mkfifo(fifo)
            fifo_fd = os.open(fifo, os.O_RDWR | os.O_NONBLOCK)
            try:
                with self.assertRaisesRegex(RuntimeError, "not a regular file"):
                    gpu_lock._validate_named_file(fifo_fd, str(fifo), "test lock")
            finally:
                os.close(fifo_fd)

    def test_hardlinked_gpu_owner_is_refused_without_truncating_target(self):
        gpu_lock = _load_source("h100_gpu_lock_owner_hardlink", H100_DIR / "gpu_lock.py")
        with tempfile.TemporaryDirectory(prefix="okc-gpu-owner-hardlink-") as temp:
            temp_dir = Path(temp)
            gpu_lock.LOCK_PATH = str(temp_dir / "gpu.lock")
            victim = temp_dir / "victim.txt"
            victim.write_text("do not truncate\n", encoding="utf-8")
            owner = temp_dir / "gpu.owner"
            os.link(victim, owner)
            gpu_lock.OWNER_PATH = str(owner)

            with self.assertRaisesRegex(RuntimeError, "links"):
                with gpu_lock.gpu_lock("test", force=True):
                    self.fail("unsafe owner file reached the protected body")

            self.assertEqual(victim.read_text(encoding="utf-8"), "do not truncate\n")
            self.assertTrue(_lock_is_available(Path(gpu_lock.LOCK_PATH)))

    def test_gpu_lock_path_replacement_while_waiting_is_rejected(self):
        gpu_lock = _load_source("h100_gpu_lock_path_swap", H100_DIR / "gpu_lock.py")
        with tempfile.TemporaryDirectory(prefix="okc-gpu-lock-swap-") as temp:
            temp_dir = Path(temp)
            lock_path = temp_dir / "gpu.lock"
            lock_path.write_text("", encoding="utf-8")
            lock_path.chmod(0o600)
            gpu_lock.LOCK_PATH = str(lock_path)
            gpu_lock.OWNER_PATH = str(temp_dir / "gpu.owner")
            real_flock = fcntl.flock

            def swap_after_lock(file_object, operation):
                result = real_flock(file_object, operation)
                replacement = temp_dir / "replacement.lock"
                replacement.write_text("", encoding="utf-8")
                replacement.chmod(0o600)
                os.replace(replacement, lock_path)
                return result

            with mock.patch.object(gpu_lock.fcntl, "flock", side_effect=swap_after_lock), \
                 self.assertRaisesRegex(RuntimeError, "links|changed while opening"):
                with gpu_lock.gpu_lock("test", force=True):
                    self.fail("replaced lock path reached the protected body")

    def test_owner_read_race_returns_unknown(self):
        gpu_lock = _load_source("h100_gpu_lock_owner_race", H100_DIR / "gpu_lock.py")
        with mock.patch.object(
            gpu_lock,
            "_read_owner_checked",
            side_effect=RuntimeError("owner file disappeared"),
        ):
            self.assertEqual(gpu_lock._read_owner(), "?")

    def test_lock_run_ignores_inherited_locked_marker(self):
        with tempfile.TemporaryDirectory(prefix="okc-gpu-stale-marker-") as temp:
            temp_dir = Path(temp)
            lock_path = temp_dir / "gpu.lock"
            owner_path = temp_dir / "gpu.owner"
            gpu_lock = _load_source("h100_gpu_lock_stale_marker", H100_DIR / "gpu_lock.py")
            gpu_lock.LOCK_PATH = str(lock_path)
            gpu_lock.OWNER_PATH = str(owner_path)

            with mock.patch.dict(sys.modules, {"gpu_lock": gpu_lock}):
                lock_run = _load_source("h100_lock_run_stale_marker", H100_DIR / "lock_run.py")

            called = []

            def inspect_child(_command, env, _lock_fd):
                called.append(True)
                self.assertEqual(env["OKC_GPU_LOCKED"], "1")
                self.assertFalse(_lock_is_available(lock_path))
                return 0

            with (
                mock.patch.dict(os.environ, {"OKC_GPU_LOCKED": "1"}),
                mock.patch.object(sys, "argv", [str(H100_DIR / "lock_run.py"), "test", "true"]),
                mock.patch.object(lock_run, "_run_child", side_effect=inspect_child),
            ):
                self.assertEqual(lock_run.main(), 0)

            self.assertEqual(called, [True])
            self.assertTrue(_lock_is_available(lock_path))

    def test_lock_run_forwards_signal_delivered_during_spawn(self):
        gpu_lock = _load_source("h100_gpu_lock_spawn_signal", H100_DIR / "gpu_lock.py")
        with mock.patch.dict(sys.modules, {"gpu_lock": gpu_lock}):
            lock_run = _load_source("h100_lock_run_spawn_signal", H100_DIR / "lock_run.py")

        class FakeChild:
            pid = 4242

            @staticmethod
            def wait():
                return -signal.SIGTERM

        outer_signals = []
        forwarded = []
        prior = signal.signal(signal.SIGTERM, lambda signum, _frame: outer_signals.append(signum))
        try:
            def spawn_during_signal(*_args, **_kwargs):
                signal.raise_signal(signal.SIGTERM)
                return FakeChild()

            with mock.patch.object(lock_run.subprocess, "Popen", side_effect=spawn_during_signal), \
                 mock.patch.object(lock_run.os, "killpg", side_effect=lambda pid, sig: forwarded.append((pid, sig))):
                result = lock_run._run_child(["true"], {}, 9)
        finally:
            signal.signal(signal.SIGTERM, prior)

        self.assertEqual(result, 128 + signal.SIGTERM)
        self.assertEqual(outer_signals, [])
        self.assertEqual(forwarded, [(FakeChild.pid, signal.SIGTERM)])

    def test_lock_survives_sigkill_of_wrapper_while_child_lives(self):
        with tempfile.TemporaryDirectory(prefix="okc-gpu-lock-inherit-") as temp:
            temp_dir = Path(temp)
            lock_path = temp_dir / "gpu.lock"
            owner_path = temp_dir / "gpu.owner"
            ready_path = temp_dir / "child.pid"
            wrapper = _spawn_lock_run(lock_path, owner_path, ready_path)
            child_pid = None
            try:
                self.assertTrue(_wait_for(ready_path.exists), "lock_run child did not start")
                child_pid = int(ready_path.read_text(encoding="utf-8"))
                wrapper.kill()
                self.assertEqual(wrapper.wait(timeout=1), -signal.SIGKILL)
                self.assertFalse(
                    _lock_is_available(lock_path),
                    "child did not retain the inherited GPU lock descriptor",
                )

                _terminate_process_group(child_pid)
                self.assertTrue(
                    _wait_for(lambda: _lock_is_available(lock_path)),
                    "GPU lock stayed held after the child exited",
                )
            finally:
                _terminate_process_group(child_pid)
                _stop_wrapper(wrapper)


class StatusShTests(unittest.TestCase):
    def test_free_status_uses_the_streamed_safe_python_probe(self):
        with tempfile.TemporaryDirectory(prefix="okc-status-atomic-") as temp:
            temp_dir = Path(temp)
            fake_bin = temp_dir / "bin"
            fake_bin.mkdir()
            _write_status_ssh(fake_bin)
            fake_nvidia_smi = fake_bin / "nvidia-smi"
            fake_nvidia_smi.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_nvidia_smi.chmod(0o755)
            lock_path = temp_dir / "gpu.lock"
            owner_path = temp_dir / "gpu.owner"

            env = os.environ.copy()
            env.update({
                "OKC_H100": "unittest@status",
                "PATH": f"{fake_bin}{os.pathsep}{env.get('PATH', '')}",
                "STATUS_LOCK": str(lock_path),
                "STATUS_OWNER": str(owner_path),
                "STATUS_PYTHON": sys.executable,
            })
            completed = subprocess.run(
                ["/bin/sh", str(STATUS_SH)],
                cwd=REPO_ROOT,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=2,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("GPU lock: free", completed.stdout)
            self.assertEqual(lock_path.stat().st_mode & 0o777, 0o600)
            source = STATUS_SH.read_text(encoding="utf-8")
            self.assertIn("python3 - --status", source)
            self.assertNotIn("flock -n", source)
            self.assertNotIn("cat /tmp/okc_gpu", source)

    def test_status_fails_closed_without_hanging_on_hostile_lock_metadata(self):
        for target in ("lock", "owner"):
            for kind in ("fifo", "symlink", "hardlink", "world-accessible"):
                with self.subTest(target=target, kind=kind), tempfile.TemporaryDirectory(
                    prefix=f"okc-status-hostile-{target}-{kind}-"
                ) as temp:
                    temp_dir = Path(temp)
                    fake_bin = temp_dir / "bin"
                    fake_bin.mkdir()
                    _write_status_ssh(fake_bin)
                    nvidia_marker = temp_dir / "nvidia-ran"
                    fake_nvidia_smi = fake_bin / "nvidia-smi"
                    fake_nvidia_smi.write_text(
                        "#!/bin/sh\n: > \"$NVIDIA_MARKER\"\nexit 0\n",
                        encoding="utf-8",
                    )
                    fake_nvidia_smi.chmod(0o755)

                    lock_path = temp_dir / "gpu.lock"
                    owner_path = temp_dir / "gpu.owner"
                    if target == "owner":
                        lock_path.write_text("", encoding="utf-8")
                        lock_path.chmod(0o600)
                    hostile_path = lock_path if target == "lock" else owner_path
                    if kind == "fifo":
                        os.mkfifo(hostile_path)
                    elif kind == "symlink":
                        victim = temp_dir / "symlink-victim"
                        victim.write_text("victim", encoding="utf-8")
                        victim.chmod(0o600)
                        hostile_path.symlink_to(victim)
                    elif kind == "hardlink":
                        victim = temp_dir / "hardlink-victim"
                        victim.write_text("victim", encoding="utf-8")
                        victim.chmod(0o600)
                        os.link(victim, hostile_path)
                    else:
                        hostile_path.write_text("public", encoding="utf-8")
                        hostile_path.chmod(0o644)

                    env = os.environ.copy()
                    env.update({
                        "NVIDIA_MARKER": str(nvidia_marker),
                        "OKC_H100": "unittest@status",
                        "PATH": f"{fake_bin}{os.pathsep}{env.get('PATH', '')}",
                        "STATUS_LOCK": str(lock_path),
                        "STATUS_OWNER": str(owner_path),
                        "STATUS_PYTHON": sys.executable,
                    })
                    completed = subprocess.run(
                        ["/bin/sh", str(STATUS_SH)],
                        cwd=REPO_ROOT,
                        env=env,
                        text=True,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        timeout=2,
                        check=False,
                    )
                    self.assertEqual(completed.returncode, 2, completed.stderr)
                    self.assertIn("GPU lock: probe failed", completed.stderr)
                    self.assertFalse(nvidia_marker.exists())

    def test_status_probe_rejects_foreign_owned_lock_and_owner(self):
        gpu_lock = _load_source("h100_gpu_lock_status_owner", H100_DIR / "gpu_lock.py")
        with tempfile.TemporaryDirectory(prefix="okc-status-owner-") as temp:
            temp_dir = Path(temp)
            lock_path = temp_dir / "gpu.lock"
            owner_path = temp_dir / "gpu.owner"
            for path in (lock_path, owner_path):
                path.write_text("owner", encoding="utf-8")
                path.chmod(0o600)
            foreign_uid = os.geteuid() + 1
            with mock.patch.object(gpu_lock.os, "geteuid", return_value=foreign_uid):
                lock_fd = os.open(lock_path, os.O_RDWR)
                try:
                    with self.assertRaisesRegex(RuntimeError, "owned by uid"):
                        gpu_lock._validate_named_file(lock_fd, str(lock_path), "GPU lock")
                finally:
                    os.close(lock_fd)
                with self.assertRaisesRegex(RuntimeError, "owned by uid"):
                    gpu_lock._read_owner_checked(str(owner_path))

    def test_each_nvidia_smi_failure_is_propagated(self):
        for failing_query, expected_code, unexpected_query in (
            ("gpu", 41, "compute"),
            ("compute", 42, None),
        ):
            with self.subTest(failing_query=failing_query), tempfile.TemporaryDirectory(
                prefix=f"okc-status-{failing_query}-"
            ) as temp:
                temp_dir = Path(temp)
                fake_bin = temp_dir / "bin"
                fake_bin.mkdir()
                calls = temp_dir / "nvidia-calls"
                _write_status_ssh(fake_bin)
                fake_nvidia_smi = fake_bin / "nvidia-smi"
                fake_nvidia_smi.write_text(
                    "#!/bin/sh\n"
                    "case \"$*\" in\n"
                    "  *--query-gpu=*) query=gpu;;\n"
                    "  *--query-compute-apps=*) query=compute;;\n"
                    "  *) exit 97;;\n"
                    "esac\n"
                    "echo \"$query\" >> \"$NVIDIA_CALLS\"\n"
                    "if [ \"$query\" = \"$FAILING_QUERY\" ]; then\n"
                    "  if [ \"$query\" = gpu ]; then exit 41; else exit 42; fi\n"
                    "fi\n"
                    "if [ \"$query\" = gpu ]; then echo '0 %, 0 MiB, 81920 MiB'; fi\n",
                    encoding="utf-8",
                )
                fake_nvidia_smi.chmod(0o755)
                lock_path = temp_dir / "gpu.lock"
                owner_path = temp_dir / "gpu.owner"

                env = os.environ.copy()
                env.update({
                    "FAILING_QUERY": failing_query,
                    "NVIDIA_CALLS": str(calls),
                    "OKC_H100": "unittest@status",
                    "PATH": f"{fake_bin}{os.pathsep}{env.get('PATH', '')}",
                    "STATUS_LOCK": str(lock_path),
                    "STATUS_OWNER": str(owner_path),
                    "STATUS_PYTHON": sys.executable,
                })
                completed = subprocess.run(
                    ["/bin/sh", str(STATUS_SH)],
                    cwd=REPO_ROOT,
                    env=env,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=2,
                    check=False,
                )
                self.assertEqual(completed.returncode, expected_code, completed.stderr)
                invoked = calls.read_text(encoding="utf-8").splitlines()
                self.assertIn(failing_query, invoked)
                if unexpected_query is not None:
                    self.assertNotIn(unexpected_query, invoked)


class WorkspaceLockTests(unittest.TestCase):
    def test_lock_identity_validation_rejects_unsafe_files(self):
        workspace_lock = _load_source(
            "h100_workspace_lock_identity", H100_DIR / "workspace_lock.py"
        )
        with tempfile.TemporaryDirectory(prefix="okc-workspace-identity-") as temp:
            temp_dir = Path(temp)

            private = temp_dir / "private.lock"
            private.write_text("", encoding="utf-8")
            private.chmod(0o600)
            fd = os.open(private, os.O_RDWR)
            try:
                workspace_lock._validate_lock_file(fd, str(private))
                private.chmod(0o606)
                with self.assertRaisesRegex(RuntimeError, "group/other"):
                    workspace_lock._validate_lock_file(fd, str(private))
                private.chmod(0o600)
                with mock.patch.object(
                    workspace_lock.os, "geteuid", return_value=os.geteuid() + 1
                ), self.assertRaisesRegex(RuntimeError, "owned by uid"):
                    workspace_lock._validate_lock_file(fd, str(private))
            finally:
                os.close(fd)

            regular = temp_dir / "regular.lock"
            regular.write_text("", encoding="utf-8")
            alias = temp_dir / "alias.lock"
            os.link(regular, alias)
            fd = os.open(regular, os.O_RDWR)
            try:
                with self.assertRaisesRegex(RuntimeError, "links"):
                    workspace_lock._validate_lock_file(fd, str(regular))
            finally:
                os.close(fd)

            old_name = temp_dir / "old.lock"
            current_name = temp_dir / "current.lock"
            current_name.write_text("old", encoding="utf-8")
            fd = os.open(current_name, os.O_RDWR)
            try:
                current_name.rename(old_name)
                current_name.write_text("new", encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "path changed"):
                    workspace_lock._validate_lock_file(fd, str(current_name))
            finally:
                os.close(fd)

            fifo = temp_dir / "fifo.lock"
            os.mkfifo(fifo)
            fd = os.open(fifo, os.O_RDWR | os.O_NONBLOCK)
            try:
                with self.assertRaisesRegex(RuntimeError, "not a regular file"):
                    workspace_lock._validate_lock_file(fd, str(fifo))
            finally:
                os.close(fd)

    def test_hardlinked_workspace_lock_is_rejected_before_child(self):
        with tempfile.TemporaryDirectory(prefix="okc-workspace-hardlink-") as temp:
            temp_dir = Path(temp)
            host, workspace = "unittest-host", "hardlinked-workspace"
            lock_path = _workspace_lock_path(temp_dir, host, workspace)
            external = temp_dir / "external"
            external.write_text("external", encoding="utf-8")
            os.link(external, lock_path)
            child_marker = temp_dir / "child-ran"
            child_code = (
                "from pathlib import Path; import sys; "
                "Path(sys.argv[1]).write_text('ran', encoding='utf-8')"
            )

            completed = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    WORKSPACE_LOCK_HARNESS,
                    str(H100_DIR),
                    str(temp_dir),
                    host,
                    workspace,
                    child_code,
                    str(child_marker),
                ],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=2,
                check=False,
            )
            self.assertEqual(completed.returncode, 2, completed.stderr)
            self.assertIn("links", completed.stderr)
            self.assertFalse(child_marker.exists())
            self.assertEqual(external.read_text(encoding="utf-8"), "external")

    def test_workspace_wrapper_forwards_signal_delivered_during_spawn(self):
        workspace_lock = _load_source(
            "h100_workspace_lock_spawn_signal", H100_DIR / "workspace_lock.py"
        )

        class FakeChild:
            pid = 4343

            @staticmethod
            def wait():
                return -signal.SIGTERM

        outer_signals = []
        forwarded = []
        prior = signal.signal(signal.SIGTERM, lambda signum, _frame: outer_signals.append(signum))
        try:
            def spawn_during_signal(*_args, **_kwargs):
                signal.raise_signal(signal.SIGTERM)
                return FakeChild()

            with mock.patch.object(workspace_lock.subprocess, "Popen", side_effect=spawn_during_signal), \
                 mock.patch.object(
                     workspace_lock.os,
                     "killpg",
                     side_effect=lambda pid, sig: forwarded.append((pid, sig)),
                 ):
                result = workspace_lock._run_child(["true"], {}, 9)
        finally:
            signal.signal(signal.SIGTERM, prior)

        self.assertEqual(result, 128 + signal.SIGTERM)
        self.assertEqual(outer_signals, [])
        self.assertEqual(forwarded, [(FakeChild.pid, signal.SIGTERM)])

    def test_ssh_aliases_for_same_endpoint_are_serialized(self):
        with tempfile.TemporaryDirectory(prefix="okc-workspace-alias-") as temp:
            temp_dir = Path(temp)
            fake_bin = temp_dir / "bin"
            fake_bin.mkdir()
            fake_ssh = fake_bin / "ssh"
            fake_ssh.write_text(
                "#!/bin/sh\n"
                "[ \"$1\" = -G ] || exit 97\n"
                "echo 'user same-user'\n"
                "echo 'hostname 203.0.113.10'\n"
                "echo 'port 2222'\n",
                encoding="utf-8",
            )
            fake_ssh.chmod(0o755)
            env = os.environ.copy()
            env["PATH"] = f"{fake_bin}{os.pathsep}{env.get('PATH', '')}"
            workspace = "alias-workspace"
            started_one = temp_dir / "started-one"
            release_one = temp_dir / "release-one"
            started_two = temp_dir / "started-two"
            release_two = temp_dir / "release-two"
            release_two.write_text("release", encoding="utf-8")

            first = _spawn_workspace_lock(
                temp_dir,
                "alias-one",
                workspace,
                SERIALIZED_CHILD,
                started_one,
                release_one,
                env=env,
            )
            second = None
            try:
                self.assertTrue(_wait_for(started_one.exists), "first alias child did not start")
                second = _spawn_workspace_lock(
                    temp_dir,
                    "alias-two",
                    workspace,
                    SERIALIZED_CHILD,
                    started_two,
                    release_two,
                    env=env,
                )
                time.sleep(0.2)
                self.assertFalse(started_two.exists(), "SSH alias bypassed the workspace lock")
                release_one.write_text("release", encoding="utf-8")
                self.assertTrue(_wait_for(started_two.exists), "second alias never acquired")
                self.assertEqual(first.wait(timeout=2), 0)
                self.assertEqual(second.wait(timeout=2), 0)
            finally:
                release_one.touch()
                _stop_wrapper(first)
                if second is not None:
                    _stop_wrapper(second)

    def test_same_host_and_workspace_are_serialized(self):
        with tempfile.TemporaryDirectory(prefix="okc-workspace-serialize-") as temp:
            temp_dir = Path(temp)
            host, workspace = "unittest-host", "same-workspace"
            started_one = temp_dir / "started-one"
            release_one = temp_dir / "release-one"
            started_two = temp_dir / "started-two"
            release_two = temp_dir / "release-two"
            release_two.write_text("release", encoding="utf-8")

            first = _spawn_workspace_lock(
                temp_dir, host, workspace, SERIALIZED_CHILD, started_one, release_one
            )
            second = None
            try:
                self.assertTrue(_wait_for(started_one.exists), "first workspace child did not start")
                second = _spawn_workspace_lock(
                    temp_dir, host, workspace, SERIALIZED_CHILD, started_two, release_two
                )
                time.sleep(0.2)
                self.assertFalse(started_two.exists(), "second workspace child bypassed the lock")

                release_one.write_text("release", encoding="utf-8")
                self.assertTrue(_wait_for(started_two.exists), "second workspace child never acquired")
                self.assertEqual(first.wait(timeout=2), 0)
                self.assertEqual(second.wait(timeout=2), 0)
            finally:
                release_one.touch()
                _stop_wrapper(first)
                if second is not None:
                    _stop_wrapper(second)

    def test_sigterm_is_forwarded_and_releases_workspace_lock(self):
        with tempfile.TemporaryDirectory(prefix="okc-workspace-signal-") as temp:
            temp_dir = Path(temp)
            host, workspace = "unittest-host", "signal-workspace"
            ready_path = temp_dir / "child.pid"
            lock_path = _workspace_lock_path(temp_dir, host, workspace)
            wrapper = _spawn_workspace_lock(
                temp_dir, host, workspace, SLEEPING_CHILD, ready_path
            )
            child_pid = None
            try:
                self.assertTrue(_wait_for(ready_path.exists), "workspace child did not start")
                child_pid = int(ready_path.read_text(encoding="utf-8"))
                time.sleep(0.05)
                wrapper.send_signal(signal.SIGTERM)
                self.assertEqual(wrapper.wait(timeout=2), 128 + signal.SIGTERM)
                self.assertTrue(_lock_is_available(lock_path))
            finally:
                _terminate_process_group(child_pid)
                _stop_wrapper(wrapper)

    def test_workspace_lock_survives_sigkill_while_child_lives(self):
        with tempfile.TemporaryDirectory(prefix="okc-workspace-inherit-") as temp:
            temp_dir = Path(temp)
            host, workspace = "unittest-host", "inherited-fd-workspace"
            ready_path = temp_dir / "child.pid"
            lock_path = _workspace_lock_path(temp_dir, host, workspace)
            wrapper = _spawn_workspace_lock(
                temp_dir, host, workspace, SLEEPING_CHILD, ready_path
            )
            child_pid = None
            try:
                self.assertTrue(_wait_for(ready_path.exists), "workspace child did not start")
                child_pid = int(ready_path.read_text(encoding="utf-8"))
                wrapper.kill()
                self.assertEqual(wrapper.wait(timeout=1), -signal.SIGKILL)
                self.assertFalse(
                    _lock_is_available(lock_path),
                    "child did not retain the inherited workspace lock descriptor",
                )

                _terminate_process_group(child_pid)
                self.assertTrue(
                    _wait_for(lambda: _lock_is_available(lock_path)),
                    "workspace lock stayed held after the child exited",
                )
            finally:
                _terminate_process_group(child_pid)
                _stop_wrapper(wrapper)


if __name__ == "__main__":
    unittest.main()
