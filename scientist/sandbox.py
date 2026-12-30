"""Run experiment code with a time limit and, where the OS allows it, an
isolated sandbox: no network, writes only inside the experiment folder, no
reading the home folder outside the project."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import signal
import site
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

OUTPUT_LIMIT = 2 * 1024 * 1024


def _quote(path: str) -> str:
    return json.dumps(os.path.realpath(path))


def _readable(project_root: Path) -> List[str]:
    paths = [str(project_root), sys.prefix, sys.base_prefix, site.getuserbase()]
    paths += [p for p in sys.path if p and os.path.isdir(p) and "site-packages" in p]
    return sorted(set(os.path.realpath(p) for p in paths))


def _mac_profile(project_root: Path, run_dir: Path) -> str:
    home = os.path.realpath(str(Path.home()))
    allowed = " ".join("(subpath {})".format(_quote(p)) for p in _readable(project_root))
    return "\n".join([
        "(version 1)", "(allow default)", "(deny network*)",
        "(deny file-write*)",
        "(allow file-write* (subpath {}) (literal \"/dev/null\"))".format(_quote(str(run_dir))),
        "(deny file-read-data (subpath {}))".format(_quote(home)),
        "(allow file-read-data {})".format(allowed),
    ])


def _linux_prefix(project_root: Path, run_dir: Path) -> List[str]:
    args = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
            "--tmpfs", str(Path.home()), "--unshare-net", "--die-with-parent"]
    for path in _readable(project_root):
        if os.path.exists(path):
            args += ["--ro-bind", path, path]
    return args + ["--bind", str(run_dir), str(run_dir)]


def isolation(project_root: Path, run_dir: Path):
    """(command prefix, name). Name 'none' means the code is not isolated."""
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        return ["sandbox-exec", "-p", _mac_profile(project_root, run_dir)], "sandbox-exec"
    if sys.platform.startswith("linux") and shutil.which("bwrap"):
        return _linux_prefix(project_root, run_dir), "bwrap"
    return [], "none"


def _limits(timeout: int, memory_mb: int):
    def apply():
        import resource
        wanted = [(resource.RLIMIT_CPU, timeout * (os.cpu_count() or 1)),
                  (resource.RLIMIT_FSIZE, 1024 * 1024 * 1024)]
        if sys.platform.startswith("linux"):  # macOS does not enforce it
            wanted.append((resource.RLIMIT_AS, memory_mb * 1024 * 1024))
        for name, value in wanted:
            try:
                resource.setrlimit(name, (value, resource.getrlimit(name)[1]))
            except (ValueError, OSError):
                pass
    return apply


def environment_info() -> Dict[str, Any]:
    try:
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, timeout=60).stdout.decode().splitlines()
    except (OSError, subprocess.SubprocessError):
        freeze = []
    return {"python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
            "cpus": os.cpu_count(), "packages": freeze}


def _command(project_root: Path, run_dir: Path, seed: int):
    prefix, name = isolation(project_root, run_dir)
    # A minimal environment keeps API keys away from experiment code.
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(Path.home()),
           "TMPDIR": str(run_dir), "MPLCONFIGDIR": str(run_dir), "MPLBACKEND": "Agg",
           "PYTHONHASHSEED": str(seed), "SCIENTIST_SEED": str(seed),
           "SCIENTIST_PROJECT": str(project_root), "PYTHONDONTWRITEBYTECODE": "1"}
    return prefix + [sys.executable, "main.py"], env, name


def spawn(project_root: Path, run_dir: Path, seed: int, memory_mb: int) -> subprocess.Popen:
    """Start run_dir/main.py as a long-lived process that answers over pipes."""
    project_root, run_dir = project_root.resolve(), run_dir.resolve()
    command, env, _ = _command(project_root, run_dir, seed)
    with open(str(run_dir / "stderr.txt"), "ab") as err:
        return subprocess.Popen(command, cwd=str(run_dir), env=env, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=err, start_new_session=True,
                                preexec_fn=_limits(24 * 3600, memory_mb))


def run(project_root: Path, run_dir: Path, seed: int, timeout: int, memory_mb: int) -> Dict[str, Any]:
    """Execute run_dir/main.py with run_dir as working folder."""
    project_root, run_dir = project_root.resolve(), run_dir.resolve()
    command, env, name = _command(project_root, run_dir, seed)
    started = time.time()
    timed_out = False
    with open(str(run_dir / "stdout.txt"), "wb") as out, open(str(run_dir / "stderr.txt"), "wb") as err:
        process = subprocess.Popen(command, cwd=str(run_dir), env=env, stdout=out, stderr=err,
                                   stdin=subprocess.DEVNULL, start_new_session=True,
                                   preexec_fn=_limits(timeout, memory_mb))
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    code = (run_dir / "main.py").read_bytes()
    return {"exit_code": process.returncode, "timed_out": timed_out,
            "duration": round(time.time() - started, 2), "isolation": name, "seed": seed,
            "code_sha256": hashlib.sha256(code).hexdigest()}


def read_output(run_dir: Path, name: str = "stdout.txt") -> str:
    path = run_dir / name
    if not path.exists():
        return ""
    with path.open("rb") as handle:
        return handle.read(OUTPUT_LIMIT).decode(errors="replace")
