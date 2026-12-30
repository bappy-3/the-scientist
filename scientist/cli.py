"""Terminal interface."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__, config, models, report, sandbox
from .engine import Engine
from .project import Project, find_root
from .tools import ToolError, Toolbox, reproduce

SESSION_HELP = """Type a research objective or instruction to plan and run it.
  ?<question>      answer from the project's records
  /status          progress and next task
  /run             continue pending tasks
  /research <topic> read a field, choose a gap, investigate it, write it up
  /discover <file> find the law behind an experiment file (no model needed)
  /search <query>  literature search (no model needed)
  /add <file>      read a document from the project
  /report          write manuscript/report.md
  /quit
Ctrl-C while working stops safely; /run or 'scientist resume' continues."""


def open_project(create: bool = False) -> Project:
    root = find_root(Path.cwd())
    if root:
        return Project(root)
    if not create:
        raise SystemExit("No project here. Run: scientist init")
    project = Project.init(Path.cwd())
    print("New research workspace: {}".format(project.root))
    return project


def ask_approval(auto: bool):
    def approve(action: str, content: str) -> bool:
        if auto:
            return True
        if not sys.stdin.isatty():
            return False
        print("\n--- The Scientist wants to {} ---".format(action))
        print(content.rstrip())
        print("---")
        try:
            return input("Allow? [y/N] ").strip().lower() in ("y", "yes")
        except EOFError:
            return False
    return approve


def engine_for(project: Project, auto: bool = False) -> Engine:
    return Engine(project, models.create(project.config()), ask_approval(auto))


def status(project: Project) -> str:
    store = project.store
    tasks = store.tasks()
    claims = store.rows("SELECT status, COUNT(*) AS n FROM claims GROUP BY status")
    experiments = store.row("SELECT COUNT(*) AS n FROM experiments")["n"]
    lines = ["Project: " + project.root.name,
             "Objective: " + (store.get_meta("objective") or "(not set)"),
             "Sources: {}   Experiments: {}   Claims: {}".format(
                 len(store.sources()), experiments,
                 ", ".join("{} {}".format(c["n"], c["status"]) for c in claims) or "0")]
    for task in tasks:
        state = task["status"]
        if state == "running" and not project.running():
            state = "interrupted"
        lines.append("  T{:<3} {:<11} {}".format(task["id"], state, task["title"]))
    waiting = next((t for t in tasks if t["status"] == "running"), None) or store.next_task()
    if waiting:
        lines.append("Next: T{} {}".format(waiting["id"], waiting["title"]))
    elif tasks:
        lines.append("No runnable tasks.")
    return "\n".join(lines)


def work(engine: Engine, max_tasks=None) -> None:
    try:
        print(engine.run(max_tasks))
    except KeyboardInterrupt:
        print("\nStopped. Progress is saved; 'scientist resume' continues.")
    except models.ModelError as exc:
        print("{}\nProgress is saved.".format(exc))


def handle(project: Project, line: str, auto: bool) -> None:
    command, _, rest = line.partition(" ")
    rest = rest.strip()
    if command == "/status":
        print(status(project))
    elif command == "/help":
        print(SESSION_HELP)
    elif command == "/report":
        print("Wrote", report.build(project))
    elif command == "/research":
        research(project, auto, rest)
    elif command == "/discover":
        discover(project, auto, Path(rest))
    elif command in ("/search", "/add"):
        tools = Toolbox(project, project.config(), ask_approval(auto))
        name, args = ("search_literature", {"query": rest}) if command == "/search" else ("ingest_file", {"path": rest})
        print(tools.call(name, args))
    elif command == "/run":
        work(engine_for(project, auto))
    elif command.startswith("/"):
        print("Unknown command. /help lists them.")
    elif line.startswith("?"):
        print(engine_for(project).ask(line[1:].strip()))
    else:
        engine = engine_for(project, auto)
        print("Planning...")
        for task_id in engine.plan(line):
            print("  T{}".format(task_id), next(t["title"] for t in project.store.tasks() if t["id"] == task_id))
        work(engine)


def research(project: Project, auto: bool, topic: str, budget: int = 80, max_gaps: int = 3) -> None:
    """The scientist chooses its own question within a topic and pursues it."""
    from .research.autopilot import Autopilot, model_or_none
    from .research.reading import ReadingError
    cfg = project.config()
    if cfg["offline"]:
        raise ToolError("Offline mode is on; reading a field needs the literature service")
    if not topic:
        raise ToolError("Give a topic, for example: scientist research \"epidemic spreading\"")
    if not project.lock():
        print("Another process is already working on this project.")
        return
    model = model_or_none(cfg)
    if model is None:
        print("No language model is configured: it will read, find gaps, decide and write a proposal,\n"
              "but cannot write the experiment itself.")
    try:
        path = Autopilot(project, cfg, topic, model, auto, ask_approval(auto), print, budget, max_gaps).run()
        print("\nWrote", path)
    except ReadingError as exc:
        raise ToolError("{} Progress is saved; run the same command to continue.".format(exc))
    except KeyboardInterrupt:
        print("\nStopped. Everything so far is saved; run the same command to continue.")
    finally:
        project.unlock()


def discover(project: Project, auto: bool, path=None, **options) -> None:
    """Start a discovery, or continue the last unfinished one."""
    from .discovery import run as discovery
    cfg = project.config()
    if not project.lock():
        print("Another process is already working on this project.")
        return
    resume, use_model = options.pop("resume", None), options.pop("consult", False)
    try:
        if path is None:
            target = resume or discovery.unfinished(project)
            if not target:
                raise ToolError("Nothing to continue. Give an experiment file.")
            print(discovery.proceed(project, cfg, target, print))
            return
        if not path.is_file():
            raise ToolError("No such file: {}".format(path))
        formulas = [(f, "researcher") for f in options.pop("formula", None) or []]
        if use_model:
            if path.suffix.lower() == ".csv":
                raise ToolError("--consult works with experiment files, not tables")
            from .discovery.worlds import read_spec
            variables, output, _ = read_spec(path)
            ideas = discovery.consult(models.create(cfg), project.store.get_meta("objective"),
                                      list(variables), output, list(variables.values()))
            print("Ideas from the model: " + ("; ".join(f for f, _ in ideas) or "none usable"))
            formulas += ideas
        print(discovery.start(project, cfg, path, ask_approval(auto), formulas=formulas, say=print, **options))
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Every measurement is saved; 'scientist discover' continues.")
    finally:
        project.unlock()


def verify(project: Project, experiment: int) -> str:
    from .discovery.ledger import Ledger, LedgerError
    row = project.store.row("SELECT dir FROM experiments WHERE id=?", (experiment,))
    path = project.root / row["dir"] / "ledger.jsonl" if row else None
    if not path or not path.exists():
        raise ToolError("E{} has no discovery record".format(experiment))
    try:
        ledger = Ledger(path)
    except LedgerError as exc:
        raise ToolError("NOT INTACT: {}".format(exc))
    return ("Intact: {} entries. All {} test measurements were predicted before they were made.\n"
            "Final hash {}\nPublish or commit this hash now, and anyone can later check that the record was not rewritten."
            .format(len(ledger.entries), sum(e["purpose"] == "confirm" for e in ledger.of("observe")), ledger.head))


def verify_research(project: Project, topic: str) -> str:
    """Check the record of a research run, named by its topic."""
    import re
    from .discovery.ledger import Ledger, LedgerError
    slug = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")[:40]
    path = project.root / "research" / slug / "ledger.jsonl"
    if not slug or not path.exists():
        raise ToolError("No research record for '{}'".format(topic))
    try:
        ledger = Ledger(path)
    except LedgerError as exc:
        raise ToolError("NOT INTACT: {}".format(exc))
    return "Intact: {} entries.\nFinal hash {}".format(len(ledger.entries), ledger.head)


def session(project: Project, auto: bool) -> None:
    print("The Scientist {}\n\n{}\n\n/help for commands.".format(__version__, status(project)))
    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if line in ("/quit", "/exit"):
            return
        if not line:
            continue
        try:
            handle(project, line, auto)
        except (models.ModelError, ToolError) as exc:
            print(exc)
        except KeyboardInterrupt:
            print("\nStopped.")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="scientist", description="A persistent, local-first research environment.")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("--yes-run-code", action="store_true",
                   help="approve experiment code and file overwrites without asking")
    sub = p.add_subparsers(dest="command")
    sub.add_parser("init", help="make this folder a research project")
    sub.add_parser("status", help="show progress")
    sub.add_parser("simulators", help="list the tested simulators research mode uses")
    doc = sub.add_parser("doctor", help="check what works on this computer")
    doc.add_argument("--model", action="store_true", help="also send the model a short test message")
    sub.add_parser("pause", help="stop a run after its current step")
    r = sub.add_parser("resume", help="continue pending tasks")
    r.add_argument("--max-tasks", type=int)
    run = sub.add_parser("run", help="plan an objective and work on it")
    run.add_argument("objective")
    run.add_argument("--plan-only", action="store_true")
    q = sub.add_parser("search", help="search the literature (no model needed)")
    q.add_argument("query")
    q.add_argument("--all-providers", action="store_true", help="search every provider, not just the default two")
    a = sub.add_parser("add", help="read a document in the project folder")
    a.add_argument("path")
    a = sub.add_parser("research", help="read a field, choose a gap, investigate it and write it up, on its own")
    a.add_argument("topic")
    a.add_argument("--autonomous", action="store_true",
                   help="run its own sandboxed experiments without asking each time")
    a.add_argument("--budget", type=int, default=80, help="most measurements per experiment (default 80)")
    a.add_argument("--max-gaps", type=int, default=3, help="most questions to try (default 3)")
    d = sub.add_parser("discover", help="find the law behind an experiment, on its own (no model needed)")
    d.add_argument("file", nargs="?", help="experiment .py or data .csv; omit to continue the last one")
    d.add_argument("--bench", action="store_true", help="you make the measurements it asks for")
    d.add_argument("--output", default="", help="for a .csv: the column to explain")
    d.add_argument("--budget", type=int, default=80, help="most measurements to use (default 80)")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--formula", action="append", help='your own hypothesis, for example "A*x/(K+x)"')
    d.add_argument("--consult", action="store_true", help="also ask the configured model for hypotheses")
    d.add_argument("--resume", help="continue a given discovery, for example E3")
    v = sub.add_parser("verify", help="check that a discovery record is intact")
    v.add_argument("experiment", help="for example E1, or a research topic")
    b = sub.add_parser("benchmark", help="measure the kernel on known laws and on noise")
    b.add_argument("--suite", choices=["dev", "heldout"], default="heldout")
    b.add_argument("--seeds", type=int, default=1)
    b.add_argument("--compare-random", action="store_true", help="also run with randomly chosen measurements")
    sub.add_parser("report", help="write manuscript/report.md and references.bib")
    rep = sub.add_parser("reproduce", help="rerun an experiment and compare")
    rep.add_argument("experiment", help="for example E1")
    t = sub.add_parser("retry", help="queue a failed task again")
    t.add_argument("task", help="for example T3")
    look = sub.add_parser("find", help="search text read in this and other projects")
    look.add_argument("query")
    look.add_argument("--in", dest="folder", help="also search projects under this folder")
    c = sub.add_parser("config", help="show or change settings")
    c.add_argument("action", nargs="?", choices=["set"])
    c.add_argument("key", nargs="?")
    c.add_argument("value", nargs="?")
    c.add_argument("--user", action="store_true", help="change the setting for all projects")
    for command in (r, run, d, rep):
        command.add_argument("--yes-run-code", action="store_true", default=argparse.SUPPRESS,
                             help="approve experiment code and file overwrites without asking")
    return p


def number(value: str) -> int:
    digits = value.lstrip("ETet")
    if not digits.isdigit():
        raise SystemExit("Expected an id such as E1 or T3, got " + value)
    return int(digits)


def find(project: Project, query: str, folder) -> None:
    """Read-only search of other projects; their memory is not merged."""
    roots = [project.root]
    if folder:
        roots += [p.parent.parent for p in Path(folder).resolve().glob("*/.scientist/scientist.db")
                  if p.parent.parent != project.root]
    for root in roots:
        other = Project(root)
        for hit in other.store.search_text(query):
            source = other.store.source(hit["source_id"])
            print("{} S{} p.{} {}\n    {}".format(root.name, hit["source_id"], hit["page"],
                                                  source["title"], " ".join(hit["snippet"].split())))
        for claim in other.store.rows("SELECT * FROM claims"):
            if any(w.lower() in claim["text"].lower() for w in query.split() if len(w) > 3):
                print("{} C{} [{}] {}".format(root.name, claim["id"], claim["status"], claim["text"]))


def doctor(contact: bool = False) -> str:
    """What works on this computer. Nothing is created, and nothing is sent unless
    contact is set: then the configured model gets one short test message."""
    root = find_root(Path.cwd())
    cfg = config.load(root / ".scientist" / "config.json" if root else Path("/nonexistent"))
    here = root or Path.cwd()
    box = sandbox.isolation(here, here)[1]
    try:
        adapter = models.create(cfg)
        model = "{} {} (not contacted)".format(cfg["provider"], cfg["model"])
    except models.ModelError:
        adapter, model = None, "not set up"
    if contact and adapter:
        try:
            adapter.complete("Reply with one word.", [{"role": "user", "content": "Say ready."}])
            model = "{} {} (answered)".format(cfg["provider"], cfg["model"])
        except models.ModelError as exc:
            model = "did not answer: {}".format(str(exc)[:200])
    return "\n".join([
        "Python:   {}".format(sys.version.split()[0]),
        "Project:  {}".format(root or "none here"),
        "Sandbox:  {}".format(box if box != "none" else "NONE: --autonomous will not start"),
        "Model:    {}".format(model),
        "Network:  {}".format("offline" if cfg["offline"] else "literature search allowed"),
        "discover works without a model or internet."])


def simulators() -> str:
    """The tested simulators research mode can choose from."""
    from .research.blocks import CATALOGUE
    out = []
    for name, entry in CATALOGUE.items():
        out += [name, "  " + entry["about"],
                "  inputs:  " + ", ".join("{} [{:g} to {:g}]".format(k, *v) for k, v in entry["ranges"].items()),
                "  outputs: " + ", ".join(entry["outputs"])]
    return "\n".join(out)


def dispatch(args: argparse.Namespace) -> int:
    cmd, auto = args.command, args.yes_run_code
    if cmd == "init":
        print("Project ready:", Project.init(Path.cwd()).root)
    elif cmd == "config":
        if args.action == "set":
            if not args.key or args.value is None:
                raise SystemExit("Usage: scientist config set KEY VALUE")
            path = config.user_config_path() if args.user else open_project().config_path
            print("{} = {!r}".format(args.key, config.set_value(path, args.key, args.value)))
        else:
            root = find_root(Path.cwd())
            path = root / ".scientist" / "config.json" if root else Path("/nonexistent")
            print(json.dumps(config.load(path), indent=2))
    elif cmd == "doctor":
        print(doctor(args.model))
    elif cmd == "simulators":
        print(simulators())
    elif cmd is None:
        session(open_project(create=True), auto)
    elif cmd == "benchmark":
        from .discovery import benchmark
        benchmark.run(args.suite, args.seeds, ("active", "random") if args.compare_random else ("active",))
    elif cmd == "research":
        research(open_project(create=True), args.autonomous or auto, args.topic, args.budget, args.max_gaps)
    elif cmd == "discover":
        path = Path(args.file).resolve() if args.file else None
        options = dict(resume=number(args.resume) if args.resume else None)
        if path:
            options.update(mode="bench" if args.bench else "simulation", output=args.output, budget=args.budget,
                           seed=args.seed, formula=args.formula, consult=args.consult)
        discover(open_project(create=True), auto, path, **options)
    elif cmd == "run":
        project = open_project(create=True)
        engine = engine_for(project, auto)
        ids = engine.plan(args.objective)
        print("Planned {} tasks.".format(len(ids)))
        if args.plan_only:
            print(status(project))
        else:
            work(engine)
    else:
        project = open_project()
        if cmd == "status":
            print(status(project))
        elif cmd == "pause":
            if project.running():
                project.pause_flag.touch()
                print("Pause requested; the run stops after its current step.")
            else:
                print("Nothing is running.")
        elif cmd == "resume":
            work(engine_for(project, auto), args.max_tasks)
        elif cmd == "search":
            tools = Toolbox(project, project.config(), ask_approval(auto))
            providers = None
            if args.all_providers:
                from .literature import PROVIDERS
                providers = list(PROVIDERS)
            print(tools.call("search_literature", {"query": args.query, "providers": providers}))
        elif cmd == "add":
            path = str(Path(args.path).resolve())
            print(Toolbox(project, project.config(), ask_approval(auto)).call("ingest_file", {"path": path}))
        elif cmd == "report":
            print("Wrote", report.build(project))
        elif cmd == "verify":
            name = args.experiment
            is_experiment = name.lstrip("Ee").isdigit()
            print(verify(project, number(name)) if is_experiment else verify_research(project, name))
        elif cmd == "reproduce":
            experiment = number(args.experiment)
            folder = project.store.row("SELECT dir FROM experiments WHERE id=?", (experiment,))
            if folder:
                folder = project.root / folder["dir"]
                source = next((folder / n for n in ("experiment.py", "main.py") if (folder / n).exists()), None)
                code = source.read_text(encoding="utf-8") if source else "(existing data only, no code)"
                if source and not ask_approval(auto)("rerun E{}".format(experiment), code):
                    print("Not run.")
                    return 1
            print(reproduce(project, project.config(), experiment))
        elif cmd == "retry":
            task = number(args.task)
            project.store.set_task(task, status="pending", attempts=0, transcript=[], result="")
            project.store.db.execute("UPDATE tasks SET status='pending' WHERE status='blocked'")
            print("T{} queued. Run: scientist resume".format(task))
        elif cmd == "find":
            find(project, args.query, args.folder)
    return 0


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(line_buffering=True)  # progress shows up in logs and pipes
    except (AttributeError, ValueError):
        pass
    args = parser().parse_args(argv)
    try:
        return dispatch(args)
    except (ToolError, models.ModelError) as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
