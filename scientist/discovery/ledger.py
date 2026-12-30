"""An append-only, hash-chained record. Each entry includes the hash of the one
before it, so an edit anywhere breaks every later link."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional


class LedgerError(Exception):
    pass


def _hash(entry: Dict[str, Any]) -> str:
    body = {k: entry[k] for k in ("n", "prev", "kind", "data")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class Ledger:
    def __init__(self, path: Optional[Path] = None):
        self.path, self.entries = path, []  # type: Optional[Path], List[Dict[str, Any]]
        if path and path.exists():
            lines = path.read_text(encoding="utf-8").splitlines()
            for number, line in enumerate(lines):
                try:
                    self.entries.append(json.loads(line))
                except ValueError:
                    if number != len(lines) - 1:
                        raise LedgerError("Line {} is damaged".format(number + 1))
                    # A crash cut the last write short; that entry never counted.
                    _rewrite(path, lines[:-1])
            self.check()

    @property
    def head(self) -> str:
        return self.entries[-1]["hash"] if self.entries else "0" * 64

    def add(self, kind: str, **data: Any) -> Dict[str, Any]:
        data = json.loads(json.dumps(data))   # exactly what a reader will see
        entry = {"n": len(self.entries), "prev": self.head, "kind": kind, "data": data}
        entry["hash"] = _hash(entry)
        if self.path:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        self.entries.append(entry)
        return entry

    def of(self, kind: str) -> List[Dict[str, Any]]:
        return [e["data"] for e in self.entries if e["kind"] == kind]

    def check(self) -> None:
        """Chain intact, and every confirmation measurement was predicted first."""
        prev, promised = "0" * 64, []
        for number, entry in enumerate(self.entries):
            if entry.get("n") != number or entry.get("prev") != prev or entry.get("hash") != _hash(entry):
                raise LedgerError("The chain breaks at entry {}: the record was altered".format(number))
            prev = entry["hash"]
            if entry["kind"] == "freeze":
                promised = [list(x) for x in entry["data"]["points"]]
            if entry["kind"] == "observe" and entry["data"]["purpose"] == "confirm":
                if entry["data"]["x"] not in promised:
                    raise LedgerError("Entry {} tests a point nobody predicted".format(number))
                promised.remove(entry["data"]["x"])


def _rewrite(path: Path, lines: List[str]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    os.replace(str(tmp), str(path))
