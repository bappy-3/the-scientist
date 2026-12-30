"""What the model can do. The evidence rules are enforced here, in code."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import documents, literature, sandbox
from .project import Project

LEVELS = ("reproduced", "supported", "preliminary", "hypothesis", "assumption", "disputed")

class ToolError(Exception):
    pass


HELP = """search_literature {"query": str, "providers": [openalex|arxiv|crossref|europepmc|semanticscholar] (optional)}
list_sources {}
read_paper {"source_id": int, "page": int (optional)}   downloads the PDF if needed; without a PDF shows the abstract
ingest_file {"path": str}   add a document from the project folder as a source
search_evidence {"query": str}   full-text search over everything read
record_claim {"text": str, "status": supported|preliminary|hypothesis|assumption|disputed, "source_id": int, "quote": str (verbatim), "experiment_id": int, "disputes": claim id}
remember {"note": str}
record_decision {"decision": str, "reason": str}
add_task {"title": str, "description": str}
list_files {"path": str (optional)}
read_file {"path": str}
write_file {"path": str, "content": str}
run_experiment {"name": str, "code": str, "seed": int}   Python; asks the researcher first; runs without network, can write only to its own folder, project root is in env SCIENTIST_PROJECT, seed in SCIENTIST_SEED
discover {"path": str, "budget": int (optional)}   finds the law behind an experiment file by itself; the file defines VARIABLES = {"name": (low, high)}, OUTPUT = "name" and experiment(name, ...) returning a number. Prefer this over run_experiment for "how does y depend on x" questions
finish {"summary": str}   the task is done
give_up {"reason": str}   the task cannot be done"""


class Toolbox:
    def __init__(self, project: Project, cfg: Dict[str, Any],
                 approve: Callable[[str, str], bool], task_id: Optional[int] = None):
        self.project, self.store, self.cfg = project, project.store, cfg
        self.approve, self.task_id = approve, task_id

    def call(self, name: str, args: Dict[str, Any]) -> str:
        method = getattr(self, "do_" + name, None)
        if not method:
            raise ToolError("Unknown action '{}'".format(name))
        try:
            result = method(**args)
        except TypeError as exc:
            raise ToolError("Wrong arguments for {}: {}".format(name, exc))
        except (documents.DocumentError, OSError, ValueError) as exc:
            raise ToolError(str(exc))
        self.store.log("tool", task=self.task_id, name=name,
                       args={k: str(v)[:200] for k, v in args.items()})
        return result

    # -- helpers
    def path(self, relative: str, write: bool = False) -> Path:
        target = (self.project.root / relative).resolve()
        try:
            inside = target.relative_to(self.project.root)
        except ValueError:
            raise ToolError("Path is outside the project: " + relative)
        if any(part.startswith(".") for part in inside.parts):
            raise ToolError("Hidden files and folders are off limits")
        if write and inside.parts and inside.parts[0].lower() == "experiments":
            raise ToolError("experiments/ holds run records; use run_experiment, or write elsewhere")
        return target

    def source(self, source_id: int) -> Dict[str, Any]:
        found = self.store.source(int(source_id))
        if not found:
            raise ToolError("No source S{}. Only cite sources that list_sources shows.".format(source_id))
        return found

    def online(self) -> None:
        if self.cfg["offline"]:
            raise ToolError("Offline mode is on; external access is disabled")

    # -- literature
    def do_search_literature(self, query: str, providers: Optional[List[str]] = None) -> str:
        self.online()
        papers, errors = literature.search(query, providers)
        lines, seen = [], set()
        for paper in papers:
            source_id = self.store.add_source(**paper)
            if source_id in seen:
                continue
            seen.add(source_id)
            lines.append("S{} ({}) {} [{}]{}\n    {}".format(
                source_id, paper.get("year") or "n.d.", paper["title"], paper["provider"],
                " cited by {}".format(paper["cited_by"]) if paper.get("cited_by") else "",
                (paper.get("abstract") or "no abstract")[:280]))
        lines += ["search error: " + e for e in errors]
        return "\n".join(lines) or "No results."

    def do_list_sources(self) -> str:
        return "\n".join("S{} ({}) {}{}".format(
            s["id"], s["year"] or "n.d.", s["title"], " [full text read]" if s["path"] else "")
            for s in self.store.sources()) or "No sources yet."

    def do_read_paper(self, source_id: int, page: int = 1) -> str:
        source = self.source(source_id)
        note = ""
        if not source["pages"] and source["pdf_url"] and not self.cfg["offline"]:
            target = self.project.root / "literature" / "S{}.pdf".format(source["id"])
            try:
                documents.download_pdf(source["pdf_url"], target)
                self.store.set_pages(source["id"], documents.extract(target))
                self.store.update("sources", source["id"], path=str(target.relative_to(self.project.root)))
                source = self.source(source_id)
            except documents.DocumentError as exc:
                note = "\n(Full text unavailable: {})".format(exc)
        pages = self.store.pages(source["id"])
        header = "S{}: {}\n{} ({})".format(source["id"], source["title"],
                                           ", ".join(source["authors"][:4]), source["year"] or "n.d.")
        if not pages:
            return "{}\nABSTRACT: {}{}".format(header, source["abstract"] or "none available", note)
        page = max(1, min(int(page), len(pages)))
        return "{}\nPage {} of {}:\n{}".format(header, page, len(pages), pages[page - 1]["text"])

    def do_ingest_file(self, path: str) -> str:
        target = self.path(path)
        if not target.is_file():
            raise ToolError("No such file: " + path)
        pages = documents.extract(target)
        relative = str(target.relative_to(self.project.root))
        found = self.store.row("SELECT id FROM sources WHERE path=?", (relative,))
        source_id = found["id"] if found else self.store.add_source(
            title=relative, provider="local file", url=relative)
        self.store.set_pages(source_id, pages)
        self.store.update("sources", source_id, path=relative)
        return "Added S{} ({} pages). Read it with read_paper.".format(source_id, len(pages))

    def do_search_evidence(self, query: str) -> str:
        hits = self.store.search_text(query)
        return "\n".join("S{} p.{}: {}".format(h["source_id"], h["page"], " ".join(h["snippet"].split()))
                         for h in hits) or "Nothing found in the documents read so far."

    # -- claims
    def do_record_claim(self, text: str, status: str, source_id: Optional[int] = None,
                        quote: str = "", experiment_id: Optional[int] = None,
                        disputes: Optional[int] = None) -> str:
        if status == "reproduced":
            raise ToolError("Only 'scientist reproduce' can mark a claim reproduced")
        if status not in LEVELS:
            raise ToolError("status must be one of " + ", ".join(LEVELS[1:]))
        # Small models fill optional fields with 0 or "" instead of leaving them out.
        source_id, experiment_id, disputes = (int(v) if v not in (None, "", 0, "0") else None
                                              for v in (source_id, experiment_id, disputes))
        page, note = None, ""
        if disputes and not self.store.row("SELECT id FROM claims WHERE id=?", (disputes,)):
            raise ToolError("No claim C{}".format(disputes))
        if source_id is not None:
            source = self.source(source_id)
            if quote:
                page = self.find_quote(source, quote)
        elif quote:
            raise ToolError("A quote needs a source_id")
        experiment = None
        if experiment_id is not None:
            experiment = self.store.row("SELECT * FROM experiments WHERE id=?", (experiment_id,))
            if not experiment:
                raise ToolError("No experiment E{}".format(experiment_id))
        if status == "supported":
            if experiment:
                if experiment["exit_code"] != 0:
                    raise ToolError("E{} failed, so it cannot support a claim".format(experiment_id))
                output = sandbox.read_output(self.project.root / experiment["dir"])
                missing = [n for n in re.findall(r"\d+\.\d+(?:[eE][-+]?\d+)?", text) if n not in output]
                if missing:
                    status = "preliminary"
                    note = "numbers not in the experiment output: " + ", ".join(missing)
            elif not (source_id and quote):
                raise ToolError("'supported' needs source_id with a verbatim quote, or experiment_id")
        claim_id = self.store.insert(
            "claims", text=text, status=status, source_id=source_id, quote=quote, page=page,
            experiment_id=experiment_id, disputes=disputes, task_id=self.task_id, note=note,
            created=time.time())
        return "Recorded C{} as {}.{}".format(claim_id, status, " Downgraded: " + note if note else "")

    def find_quote(self, source: Dict[str, Any], quote: str) -> Optional[int]:
        wanted = documents.normalise(quote)
        if len(wanted) < 20:
            raise ToolError("Quote at least 20 characters")
        for page in self.store.pages(source["id"]):
            if wanted in documents.normalise(page["text"]):
                return int(page["page"])
        if wanted in documents.normalise(source["abstract"] or ""):
            return None
        raise ToolError("That quote is not in S{}. Copy it exactly from the text, or do not "
                        "record it as a quote.".format(source["id"]))

    # -- memory and planning
    def do_remember(self, note: str) -> str:
        self.project.append("memory.md", note)
        return "Saved to project memory."

    def do_record_decision(self, decision: str, reason: str = "") -> str:
        self.project.append("decisions.md", "{} (reason: {})".format(decision, reason or "not given"))
        return "Decision recorded."

    def do_add_task(self, title: str, description: str = "") -> str:
        if len([t for t in self.store.tasks() if t["status"] == "pending"]) >= 30:
            raise ToolError("Too many pending tasks")
        depends = [self.task_id] if self.task_id else []
        return "Added task T{}.".format(self.store.add_task(title, description, depends))

    # -- files and experiments
    def do_list_files(self, path: str = ".") -> str:
        base = self.path(path)
        names = []
        for item in sorted(base.rglob("*")):
            relative = item.relative_to(self.project.root)
            if item.is_file() and not any(p.startswith(".") for p in relative.parts):
                names.append(str(relative))
        return "\n".join(names[:200]) or "No files."

    def do_read_file(self, path: str) -> str:
        return self.path(path).read_text(encoding="utf-8", errors="replace")

    def do_write_file(self, path: str, content: str) -> str:
        target = self.path(path, write=True)
        if target.exists() and not self.approve("overwrite " + path, content):
            raise ToolError("The researcher declined to overwrite " + path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return "Wrote {} ({} characters).".format(path, len(content))

    def do_run_experiment(self, name: str, code: str, seed: int = 0) -> str:
        slug = re.sub(r"[^a-zA-Z0-9]+", "-", name).strip("-")[:40] or "run"
        isolated = sandbox.isolation(self.project.root, self.project.root / "experiments")[1]
        warning = "" if isolated != "none" else "\nWARNING: no sandbox on this system; full access."
        if not self.approve("run experiment '{}' (sandbox: {}){}".format(slug, isolated, warning), code):
            raise ToolError("The researcher did not approve running this code")
        experiment_id, run_dir = new_run(self.project, name, slug, int(seed), self.task_id)
        (run_dir / "main.py").write_text(code, encoding="utf-8")
        execute(self.project, self.cfg, experiment_id, run_dir, name, int(seed))
        meta = json.loads((run_dir / "record.json").read_text(encoding="utf-8"))
        return "E{} exit code {}{} in {}s\nSTDOUT:\n{}\nSTDERR:\n{}".format(
            experiment_id, meta["exit_code"], " (TIMED OUT)" if meta["timed_out"] else "",
            meta["duration"], sandbox.read_output(run_dir)[-3000:],
            sandbox.read_output(run_dir, "stderr.txt")[-2000:])

    def do_discover(self, path: str, budget: int = 80) -> str:
        from .discovery import run as discovery
        target = self.path(path)
        if not target.is_file():
            raise ToolError("No such file: " + path)
        return discovery.start(self.project, self.cfg, target, self.approve, budget=int(budget),
                               task_id=self.task_id)


def new_run(project: Project, name: str, slug: str, seed: int, task_id: Optional[int]):
    """Reserve an id and folder first, so an interrupted run stays on record."""
    experiment_id = project.store.insert(
        "experiments", name=name, dir="", seed=seed, task_id=task_id, created=time.time())
    run_dir = project.root / "experiments" / "E{:03d}-{}".format(experiment_id, slug)
    number = 1
    while run_dir.exists():
        number += 1
        run_dir = run_dir.with_name("E{:03d}-{}-{}".format(experiment_id, slug, number))
    run_dir.mkdir(parents=True)
    project.store.update("experiments", experiment_id, dir=str(run_dir.relative_to(project.root)))
    return experiment_id, run_dir


def execute(project: Project, cfg: Dict[str, Any], experiment_id: int, run_dir: Path,
            name: str, seed: int) -> None:
    meta = sandbox.run(project.root, run_dir, seed, cfg["code_timeout"], cfg["code_memory_mb"])
    record = dict(meta, name=name, environment=sandbox.environment_info())
    if (project.root / "datasets").is_dir():
        record["datasets"] = _hashes(project.root / "datasets")
    (run_dir / "record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    project.store.update("experiments", experiment_id, exit_code=meta["exit_code"],
                         duration=meta["duration"], code_sha256=meta["code_sha256"])


def _hashes(folder: Path) -> Dict[str, str]:
    out = {}
    for path in sorted(folder.rglob("*"))[:500]:
        if path.is_file() and not path.is_symlink():
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(block)
            out[str(path.relative_to(folder))] = digest.hexdigest()
    return out


def reproduce(project: Project, cfg: Dict[str, Any], experiment_id: int) -> str:
    """Rerun a recorded experiment in a fresh folder and compare its output."""
    original = project.store.row("SELECT * FROM experiments WHERE id=?", (experiment_id,))
    if not original:
        raise ToolError("No experiment E{}".format(experiment_id))
    if (project.root / original["dir"] / "ledger.jsonl").exists():
        from .discovery import run as discovery
        return discovery.replicate(project, cfg, experiment_id)
    if original["exit_code"] != 0:
        raise ToolError("E{} failed, so there is no result to reproduce".format(experiment_id))
    source_dir = project.root / original["dir"]
    new_id, run_dir = new_run(project, original["name"] + " (rerun)", "rerun-of-E{}".format(experiment_id),
                              original["seed"], None)
    shutil.copyfile(str(source_dir / "main.py"), str(run_dir / "main.py"))
    execute(project, cfg, new_id, run_dir, original["name"] + " (rerun)", original["seed"])
    same = (project.store.row("SELECT exit_code FROM experiments WHERE id=?", (new_id,))["exit_code"] == 0
            and sandbox.read_output(source_dir) == sandbox.read_output(run_dir)
            and sandbox.read_output(source_dir).strip() != "")
    project.store.log("reproduce", original=experiment_id, rerun=new_id, same=same)
    if not same:
        return "E{} did NOT reproduce: rerun E{} gave different or empty output.".format(experiment_id, new_id)
    project.store.update("experiments", experiment_id, reproduced=1)
    project.store.db.execute(
        "UPDATE claims SET status='reproduced' WHERE experiment_id=? AND status='supported'",
        (experiment_id,))
    return "E{} reproduced (rerun E{}, identical output, same machine).".format(experiment_id, new_id)
