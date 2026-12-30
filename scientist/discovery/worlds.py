"""Where measurements come from: a simulation, a person at a bench, or a table."""
from __future__ import annotations

import ast
import csv
import json
import math
import os
import select
import signal
import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np

from .. import sandbox

NAME_ERROR = "variable names must be valid identifiers and not a function name such as exp"


class WorldError(Exception):
    pass


class World:
    repeats = True      # can the same point be measured twice?
    digits = 6          # precision of requested settings

    def __init__(self, names: List[str], limits, output: str = "y"):
        from .expr import UNARY
        self.names, self.output = list(names), output
        self.limits = np.array(limits, float).reshape(-1, 2)
        if not self.names or len(self.names) > 8:
            raise WorldError("Between 1 and 8 variables are supported, got {}".format(len(self.names)))
        if any(not n.isidentifier() or n in UNARY for n in self.names) or len(set(self.names)) != len(self.names):
            raise WorldError(NAME_ERROR)
        if not np.all(np.isfinite(self.limits)) or np.any(self.limits[:, 0] >= self.limits[:, 1]):
            raise WorldError("Every variable needs a range (low, high) with low < high")
        low, high = self.limits[:, 0], self.limits[:, 1]
        self.log_axes = (low > 0) & (high > 20 * np.maximum(low, 1e-300))

    def from_unit(self, U: np.ndarray) -> np.ndarray:
        low, high = self.limits[:, 0], self.limits[:, 1]
        with np.errstate(all="ignore"):
            log = low * np.exp(U * np.log(np.where(self.log_axes, high / np.where(low == 0, 1, low), 1)))
        X = np.where(self.log_axes, log, low + U * (high - low))
        return np.array([[float("{:.{}g}".format(v, self.digits)) for v in row] for row in X]).reshape(len(U), -1)

    def pool(self, rng: np.random.Generator, count: int) -> np.ndarray:
        U = rng.random((count, len(self.names)))
        edge = rng.random(U.shape) < 0.12           # laws break at the edges
        U = np.where(edge, np.round(U), U)
        return self.from_unit(U)

    def initial(self, rng: np.random.Generator, count: int) -> np.ndarray:
        d = len(self.names)
        U = np.column_stack([(rng.permutation(count) + rng.random(count)) / count for _ in range(d)])
        return self.from_unit(U)

    def measure(self, x: np.ndarray) -> Optional[float]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class FunctionWorld(World):
    def __init__(self, names, limits, function: Callable, noise: float = 0.0, relative: bool = False, seed: int = 0):
        super().__init__(names, limits)
        self.function, self.noise, self.relative = function, noise, relative
        self.rng = np.random.default_rng(seed)

    def measure(self, x):
        value = float(self.function(*x))
        return value + self.noise * (abs(value) if self.relative else 1.0) * self.rng.normal()


def read_spec(path: Path) -> Tuple[dict, str, bool]:
    """VARIABLES and OUTPUT from an experiment file, without running it."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError) as exc:
        raise WorldError("Cannot read {}: {}".format(path.name, exc))
    found, has_function = {}, False
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("VARIABLES", "OUTPUT"):
                try:
                    found[node.targets[0].id] = ast.literal_eval(node.value)
                except ValueError:
                    raise WorldError("{} must be a plain literal".format(node.targets[0].id))
        if isinstance(node, ast.FunctionDef) and node.name == "experiment":
            has_function = True
    spec = found.get("VARIABLES")
    if not isinstance(spec, dict) or not all(isinstance(v, (tuple, list)) and len(v) == 2 for v in spec.values()):
        raise WorldError('{} needs: VARIABLES = {{"name": (low, high), ...}}'.format(path.name))
    return spec, str(found.get("OUTPUT", "y")), has_function


WORKER = """import json, os, sys
real = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)
import experiment as module
for line in sys.stdin:
    try:
        reply = {"y": float(module.experiment(**json.loads(line)))}
    except Exception as exc:
        reply = {"error": "%s: %s" % (type(exc).__name__, exc)}
    real.write(json.dumps(reply) + "\\n")
    real.flush()
"""


class SimulationWorld(World):
    """experiment(**variables) from a Python file, in a sandboxed process."""

    def __init__(self, project_root: Path, run_dir: Path, timeout: int, memory_mb: int, seed: int = 0):
        spec, output, has_function = read_spec(run_dir / "experiment.py")
        if not has_function:
            raise WorldError("The file has no experiment(...) function. For a real bench use --bench.")
        super().__init__(list(spec), list(spec.values()), output)
        (run_dir / "main.py").write_text(WORKER, encoding="utf-8")
        self.args, self.timeout, self.process = (project_root, run_dir, seed, memory_mb), timeout, None

    def measure(self, x):
        if self.process is None or self.process.poll() is not None:
            self.process = sandbox.spawn(*self.args)
            self.buffer = b""
        request = json.dumps(dict(zip(self.names, map(float, x)))) + "\n"
        try:
            self.process.stdin.write(request.encode())
            self.process.stdin.flush()
            reply = json.loads(self._line().decode())
        except (OSError, ValueError):
            self.close()
            return None
        value = reply.get("y")
        self.error = reply.get("error", "")
        return value if value is not None and math.isfinite(value) else None

    def _line(self) -> bytes:
        deadline = time.time() + self.timeout
        fd = self.process.stdout.fileno()
        while b"\n" not in self.buffer:
            if not select.select([fd], [], [], max(0, deadline - time.time()))[0]:
                raise OSError("measurement timed out")
            data = os.read(fd, 65536)
            if not data:
                raise OSError("experiment process ended")
            self.buffer += data
        line, self.buffer = self.buffer.split(b"\n", 1)
        return line

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except OSError:
                    pass
            self.process.wait()
            self.process.stdin.close()
            self.process.stdout.close()
            self.process = None


class BenchWorld(World):
    """A person makes the measurement the kernel asks for."""
    digits = 3

    def __init__(self, spec: dict, output: str, ask: Callable[[str], str] = input, say: Callable = print):
        super().__init__(list(spec), list(spec.values()), output)
        self.ask, self.say, self.count = ask, say, 0

    def measure(self, x):
        self.count += 1
        self.say("\nMeasurement needed. Set:")
        for name, value in zip(self.names, x):
            self.say("   {} = {:g}".format(name, value))
        while True:
            answer = self.ask("Measured {} (or 'fail'): ".format(self.output)).strip()
            if answer.lower() == "fail":
                return None
            try:
                value = float(answer)
            except ValueError:
                self.say("Enter a number, or 'fail' if it could not be measured. Ctrl-C saves and stops.")
                continue
            if math.isfinite(value):
                return value


class TableWorld(World):
    """A dataset. The kernel sees only the rows it asks for, so the rest stay
    unseen for tests."""
    repeats = False

    def __init__(self, path: Path, output: str):
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        if not rows or output not in rows[0]:
            raise WorldError("The table has no column '{}'. Columns: {}".format(
                output, ", ".join(rows[0]) if rows else "none"))
        names = [c for c in rows[0] if c != output]
        keep = []
        for row in rows:
            try:
                values = [float(row[c]) for c in names + [output]]
            except (TypeError, ValueError):
                continue
            if all(map(math.isfinite, values)):
                keep.append(values)
        self.dropped = len(rows) - len(keep)
        if len(keep) < 30:
            raise WorldError("Only {} complete numeric rows; at least 30 are needed".format(len(keep)))
        data = np.array(keep)
        self.X, self.Y, self.taken = data[:, :-1], data[:, -1], set()
        super().__init__(names, np.column_stack([self.X.min(axis=0), self.X.max(axis=0)]), output)

    def _free(self) -> np.ndarray:
        return np.array([i for i in range(len(self.X)) if i not in self.taken], int)

    def pool(self, rng, count):
        free = self._free()
        return self.X[rng.choice(free, min(count, len(free)), replace=False)]

    def initial(self, rng, count):
        return self.pool(rng, count)

    def mark(self, x) -> Optional[int]:
        hits = [i for i in np.flatnonzero((self.X == np.asarray(x)).all(axis=1)) if i not in self.taken]
        if hits:
            self.taken.add(int(hits[0]))
            return int(hits[0])
        return None

    def measure(self, x):
        row = self.mark(x)
        return None if row is None else float(self.Y[row])
