"""A project is a folder with a .scientist directory holding its memory."""
from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
from typing import Optional

from . import config as config_mod
from .store import Store

FOLDERS = ("literature", "datasets", "experiments", "results", "manuscript")

IDENTITY = """# Project identity

Name: {name}
Created: {date}

Edit this file to tell The Scientist about the project: field, constraints,
preferred methods, anything it should always keep in mind.
"""


def today() -> str:
    return datetime.date.today().isoformat()


def find_root(start: Path) -> Optional[Path]:
    """Nearest folder at or above `start` that is a project."""
    start = start.resolve()
    for folder in [start] + list(start.parents):
        if (folder / ".scientist" / "scientist.db").exists():
            return folder
    return None


class Project:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.dir = self.root / ".scientist"
        if not (self.dir / "scientist.db").exists():
            raise SystemExit("No project here. Run: scientist init")
        self.store = Store(self.dir / "scientist.db")

    @classmethod
    def init(cls, root: Path) -> "Project":
        root = root.resolve()
        if root == Path.home().resolve() or root.parent == root:
            raise SystemExit("Refusing to make {} a research project. Use a dedicated folder.".format(root))
        meta = root / ".scientist"
        meta.mkdir(parents=True, exist_ok=True)
        for name in FOLDERS:
            (root / name).mkdir(exist_ok=True)
        _create(meta / "identity.md", IDENTITY.format(name=root.name, date=today()))
        _create(meta / "memory.md", "# Project memory\n\nNotes added by The Scientist and by you.\n")
        _create(meta / "decisions.md", "# Decisions\n")
        _create(meta / "config.json", "{}\n")
        _create(root / "README.md", "# {}\n".format(root.name))
        Store(meta / "scientist.db").close()
        project = cls(root)
        project.snapshot()
        return project

    @property
    def config_path(self) -> Path:
        return self.dir / "config.json"

    def config(self):
        return config_mod.load(self.config_path)

    # -- human-readable memory
    def read(self, name: str) -> str:
        path = self.dir / name
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def append(self, name: str, text: str) -> None:
        with (self.dir / name).open("a", encoding="utf-8") as handle:
            handle.write("\n- [{}] {}\n".format(today(), " ".join(text.split())))

    # -- pause flag, settable from another terminal
    @property
    def pause_flag(self) -> Path:
        return self.dir / "pause"

    # -- one runner at a time
    def lock(self) -> bool:
        path = self.dir / "lock"
        for _ in range(2):
            try:
                fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                if _alive(path):
                    return False
                path.unlink()
                continue
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return True
        return False

    def unlock(self) -> None:
        path = self.dir / "lock"
        if path.exists():
            path.unlink()

    def running(self) -> bool:
        path = self.dir / "lock"
        return path.exists() and _alive(path)

    def snapshot(self) -> None:
        """Readable JSON mirrors of the queue and state."""
        tasks = self.store.tasks()
        queue = [{k: t[k] for k in ("id", "title", "status", "depends", "attempts", "result")}
                 for t in tasks]
        counts = {}
        for task in tasks:
            counts[task["status"]] = counts.get(task["status"], 0) + 1
        state = {"objective": self.store.get_meta("objective"), "tasks": counts,
                 "sources": len(self.store.sources()), "updated": today()}
        _write(self.dir / "task_queue.json", json.dumps(queue, indent=2))
        _write(self.dir / "state.json", json.dumps(state, indent=2))


def _create(path: Path, text: str) -> None:
    if not path.exists():
        path.write_text(text, encoding="utf-8")


def _write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text + "\n", encoding="utf-8")
    os.replace(str(tmp), str(path))


def _alive(lock_path: Path) -> bool:
    try:
        os.kill(int(lock_path.read_text()), 0)
    except (ValueError, OSError):
        return False
    return True
