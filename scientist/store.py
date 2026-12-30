"""SQLite store for one project: tasks, sources, document text, claims,
experiments and an append-only event log."""
from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS tasks (
  id INTEGER PRIMARY KEY, title TEXT NOT NULL, description TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL DEFAULT 'pending', depends TEXT NOT NULL DEFAULT '[]',
  attempts INTEGER NOT NULL DEFAULT 0, result TEXT NOT NULL DEFAULT '',
  transcript TEXT NOT NULL DEFAULT '[]', created REAL, updated REAL);
CREATE TABLE IF NOT EXISTS sources (
  id INTEGER PRIMARY KEY, key TEXT UNIQUE NOT NULL, title TEXT NOT NULL,
  authors TEXT NOT NULL DEFAULT '[]', year INTEGER, venue TEXT, abstract TEXT,
  url TEXT, pdf_url TEXT, doi TEXT, arxiv_id TEXT, provider TEXT,
  cited_by INTEGER, path TEXT, pages INTEGER NOT NULL DEFAULT 0, added REAL);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(
  source_id UNINDEXED, page UNINDEXED, text);
CREATE TABLE IF NOT EXISTS claims (
  id INTEGER PRIMARY KEY, text TEXT NOT NULL, status TEXT NOT NULL,
  source_id INTEGER, quote TEXT, page INTEGER, experiment_id INTEGER,
  disputes INTEGER, task_id INTEGER, note TEXT NOT NULL DEFAULT '', created REAL);
CREATE TABLE IF NOT EXISTS experiments (
  id INTEGER PRIMARY KEY, name TEXT NOT NULL, dir TEXT NOT NULL,
  exit_code INTEGER, duration REAL, seed INTEGER, code_sha256 TEXT,
  reproduced INTEGER NOT NULL DEFAULT 0, task_id INTEGER, created REAL);
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY, ts REAL, kind TEXT, data TEXT);
"""


def source_key(doi: str = "", arxiv_id: str = "", title: str = "") -> str:
    if arxiv_id:
        return "arxiv:" + re.sub(r"v\d+$", "", arxiv_id.lower())
    if doi:
        doi = doi.lower().replace("https://doi.org/", "")
        if doi.startswith("10.48550/arxiv."):
            return "arxiv:" + doi.split("arxiv.", 1)[1]
        return "doi:" + doi
    return "title:" + re.sub(r"[^a-z0-9]+", "", title.lower())


class Store:
    def __init__(self, path: Path):
        self.db = sqlite3.connect(str(path), timeout=30, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    def rows(self, sql: str, args: Iterable[Any] = ()) -> List[Dict[str, Any]]:
        return [dict(r) for r in self.db.execute(sql, tuple(args))]

    def row(self, sql: str, args: Iterable[Any] = ()) -> Optional[Dict[str, Any]]:
        found = self.db.execute(sql, tuple(args)).fetchone()
        return dict(found) if found else None

    def insert(self, table: str, **values: Any) -> int:
        cols = ",".join(values)
        marks = ",".join("?" * len(values))
        cur = self.db.execute(
            "INSERT INTO {} ({}) VALUES ({})".format(table, cols, marks), tuple(values.values()))
        return cur.lastrowid

    def update(self, table: str, row_id: int, **values: Any) -> None:
        sets = ",".join(k + "=?" for k in values)
        self.db.execute("UPDATE {} SET {} WHERE id=?".format(table, sets),
                        tuple(values.values()) + (row_id,))

    # -- meta and events
    def get_meta(self, key: str, default: str = "") -> str:
        found = self.row("SELECT value FROM meta WHERE key=?", (key,))
        return found["value"] if found else default

    def set_meta(self, key: str, value: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, value))

    def log(self, kind: str, **data: Any) -> None:
        self.insert("events", ts=time.time(), kind=kind, data=json.dumps(data))

    # -- tasks
    def add_task(self, title: str, description: str = "", depends: Optional[List[int]] = None) -> int:
        now = time.time()
        task_id = self.insert("tasks", title=title, description=description,
                              depends=json.dumps(depends or []), created=now, updated=now)
        self.log("task_added", id=task_id, title=title)
        return task_id

    def tasks(self) -> List[Dict[str, Any]]:
        found = self.rows("SELECT * FROM tasks ORDER BY id")
        for task in found:
            task["depends"] = json.loads(task["depends"])
            task["transcript"] = json.loads(task["transcript"])
        return found

    def set_task(self, task_id: int, **values: Any) -> None:
        if "transcript" in values:
            values["transcript"] = json.dumps(values["transcript"])
        values["updated"] = time.time()
        self.update("tasks", task_id, **values)

    def next_task(self) -> Optional[Dict[str, Any]]:
        """First pending task whose dependencies are done. Tasks that can no
        longer run are marked blocked."""
        tasks = self.tasks()
        status = {t["id"]: t["status"] for t in tasks}
        for task in tasks:
            if task["status"] != "pending":
                continue
            states = [status.get(d, "done") for d in task["depends"]]
            if any(s in ("failed", "blocked") for s in states):
                self.set_task(task["id"], status="blocked")
                status[task["id"]] = "blocked"
                continue
            if all(s == "done" for s in states):
                return task
        return None

    # -- sources and text
    def add_source(self, title: str, **fields: Any) -> int:
        key = source_key(fields.get("doi") or "", fields.get("arxiv_id") or "", title)
        authors = json.dumps(fields.pop("authors", []) or [])
        found = self.row("SELECT * FROM sources WHERE key=?", (key,))
        if found:
            # Fill gaps only; never overwrite what is already recorded.
            gaps = {k: v for k, v in fields.items() if v and not found.get(k)}
            if gaps:
                self.update("sources", found["id"], **gaps)
            return found["id"]
        return self.insert("sources", key=key, title=title, authors=authors,
                           added=time.time(), **fields)

    def source(self, source_id: int) -> Optional[Dict[str, Any]]:
        found = self.row("SELECT * FROM sources WHERE id=?", (source_id,))
        if found:
            found["authors"] = json.loads(found["authors"])
        return found

    def sources(self) -> List[Dict[str, Any]]:
        found = self.rows("SELECT * FROM sources ORDER BY id")
        for src in found:
            src["authors"] = json.loads(src["authors"])
        return found

    def set_pages(self, source_id: int, pages: List[str]) -> None:
        self.db.execute("DELETE FROM chunks WHERE source_id=?", (source_id,))
        for number, text in enumerate(pages, 1):
            self.db.execute("INSERT INTO chunks VALUES (?,?,?)", (source_id, number, text))
        self.update("sources", source_id, pages=len(pages))

    def pages(self, source_id: int) -> List[Dict[str, Any]]:
        return self.rows("SELECT page, text FROM chunks WHERE source_id=? ORDER BY CAST(page AS INTEGER)",
                         (source_id,))

    def search_text(self, query: str, limit: int = 6) -> List[Dict[str, Any]]:
        words = re.findall(r"\w+", query)
        if not words:
            return []
        match = " OR ".join('"{}"'.format(w) for w in words)
        return self.rows(
            "SELECT source_id, page, snippet(chunks, 2, '', '', ' ... ', 48) AS snippet "
            "FROM chunks WHERE chunks MATCH ? ORDER BY rank LIMIT ?", (match, limit))
