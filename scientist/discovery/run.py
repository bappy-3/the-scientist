"""Discovery inside a project: files, approval, resuming, reports, replication."""
from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import sandbox
from ..project import Project
from .expr import Model, parse
from .kernel import Discovery, DiscoveryError
from .ledger import Ledger, LedgerError
from .search import same
from .worlds import BenchWorld, SimulationWorld, TableWorld, World, WorldError, read_spec

VERDICTS = {
    "law": "LAW FOUND. It predicted fresh measurements it had never seen, and its rivals did not.",
    "underdetermined": "UNDERDETERMINED. This law survived its tests, but other formulas also remain possible.",
    "no_effect": "NO EFFECT. Within the noise, the output does not depend on these variables.",
    "unknown": "UNKNOWN. No formula tried here survived testing. No law is claimed.",
}


def _fail(message: str):
    from ..tools import ToolError
    raise ToolError(message)


def world_for(project: Project, cfg: Dict[str, Any], run_dir: Path, spec: Dict[str, Any], seed: int,
              ask: Callable = input) -> World:
    if spec["mode"] == "table":
        return TableWorld(run_dir / "table.csv", spec["output"])
    if spec["mode"] == "bench":
        variables, output, _ = read_spec(run_dir / "experiment.py")
        return BenchWorld(variables, output, ask)
    return SimulationWorld(project.root, run_dir, cfg["code_timeout"], cfg["code_memory_mb"], seed)


def start(project: Project, cfg: Dict[str, Any], path: Path, approve: Callable[[str, str], bool],
          mode: str = "simulation", output: str = "", budget: int = 80, seed: int = 0,
          formulas: Sequence[Tuple[str, str]] = (), task_id: Optional[int] = None,
          model_written: bool = False, say: Callable[[str], None] = lambda s: None, ask: Callable = input) -> str:
    from ..tools import new_run
    if path.suffix.lower() == ".csv":
        mode = "table"
        if not output:
            _fail("Name the column to explain with --output")
    try:
        if mode == "table":
            TableWorld(path, output)
        else:
            _, output, has_function = read_spec(path)
            if mode == "simulation" and not has_function:
                _fail("{} has no experiment(...) function. For a real bench, use --bench.".format(path.name))
    except WorldError as exc:
        _fail(str(exc))
    if mode == "simulation":
        isolated = sandbox.isolation(project.root, project.root / "experiments")[1]
        warning = "" if isolated != "none" else " WARNING: no sandbox on this system; full access."
        if not approve("run {} up to {} times (sandbox: {}){}".format(path.name, budget, isolated, warning),
                       path.read_text(encoding="utf-8")):
            _fail("The researcher did not approve running this experiment")
    experiment_id, run_dir = new_run(project, "Discovery: " + path.stem, "discovery-" + path.stem[:24], seed, task_id)
    shutil.copyfile(str(path), str(run_dir / ("table.csv" if mode == "table" else "experiment.py")))
    spec = {"mode": mode, "output": output, "budget": budget, "seed": seed, "formulas": list(map(list, formulas)), "model_written": model_written,
            "environment": sandbox.environment_info()}
    (run_dir / "discovery.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return proceed(project, cfg, experiment_id, say, ask)


def proceed(project: Project, cfg: Dict[str, Any], experiment_id: int,
            say: Callable[[str], None] = lambda s: None, ask: Callable = input) -> str:
    """Start or continue a discovery. Everything needed is in its folder."""
    row = project.store.row("SELECT * FROM experiments WHERE id=?", (experiment_id,))
    run_dir = project.root / row["dir"] if row else None
    if not run_dir or not (run_dir / "discovery.json").exists():
        _fail("E{} is not a discovery".format(experiment_id))
    spec = json.loads((run_dir / "discovery.json").read_text(encoding="utf-8"))
    began, world = time.time(), None
    try:
        world = world_for(project, cfg, run_dir, spec, spec["seed"], ask)
        seeds = []
        for formula, origin in spec["formulas"]:
            try:
                seeds.append((parse(formula, world.names), origin))
            except ValueError as exc:
                say("Skipping formula {!r}: {}".format(formula, exc))
        ledger = Ledger(run_dir / "ledger.jsonl")
        result = Discovery(world, ledger, spec["budget"], spec["seed"], seeds, say).run()
    except (WorldError, DiscoveryError, LedgerError) as exc:
        _fail(str(exc))
    finally:
        if world is not None:
            world.close()
    return _conclude(project, experiment_id, run_dir, world, ledger, result, time.time() - began,
                     spec.get("model_written", False))


def unfinished(project: Project) -> Optional[int]:
    for row in project.store.rows("SELECT * FROM experiments WHERE exit_code IS NULL ORDER BY id DESC"):
        if row["dir"] and (project.root / row["dir"] / "discovery.json").exists():
            return row["id"]
    return None


def _conclude(project, experiment_id, run_dir, world, ledger, result, seconds,
              model_written=False) -> str:
    text = render(world, ledger, result)
    (run_dir / "report.md").write_text(text, encoding="utf-8")
    (run_dir / "stdout.txt").write_text(text, encoding="utf-8")
    if result.get("law") and result["verdict"] in ("law", "underdetermined"):
        (run_dir / "law.py").write_text(law_code(world, result), encoding="utf-8")
    store = project.store
    already = store.row("SELECT exit_code FROM experiments WHERE id=?", (experiment_id,))["exit_code"] is not None
    if not already:
        store.update("experiments", experiment_id, exit_code=0, duration=round(seconds, 2), code_sha256=ledger.head)
        claim = {"law": "{} = {}".format(world.output, result.get("formula")),
                 "underdetermined": "{} = {} (other formulas also fit)".format(world.output, result.get("formula")),
                 "no_effect": "{} shows no dependence on {}".format(world.output, ", ".join(world.names)),
                 }.get(result["verdict"])
        if claim and model_written:            # nobody has checked that the simulation matches reality
            claim = "In a simulation written by a language model: " + claim
        if claim:
            store.insert("claims", text=claim + ", within " + domain(world), experiment_id=experiment_id,
                         status="preliminary" if model_written or result["verdict"] == "underdetermined" else "supported",
                         created=time.time())
        project.append("memory.md", "Discovery E{}: {}{}".format(
            experiment_id, result["verdict"], " " + claim if claim else " after {} refuted theories".format(
                len(result["refuted"]))))
        store.log("discovery", id=experiment_id, verdict=result["verdict"], head=ledger.head)
        project.snapshot()
    return "E{}\n{}\nFolder: {}".format(experiment_id, text, run_dir.relative_to(project.root))


def domain(world: World) -> str:
    return ", ".join("{:g} <= {} <= {:g}".format(low, name, high)
                     for name, (low, high) in zip(world.names, world.limits))


def render(world: World, ledger: Ledger, result: Dict[str, Any]) -> str:
    out = ["# " + VERDICTS[result["verdict"]], ""]
    if result.get("formula") and result["verdict"] != "no_effect":
        out += ["    {} = {}".format(world.output, result["formula"]), "",
                "Tested range: " + domain(world), "",
                "Constants, in order of appearance (95% interval): " + ", ".join(
                    "{:.5g} +/- {:.2g}".format(v, s) for v, s in result["constants"]), "",
                "Scatter the law leaves unexplained: {:.3g}{}".format(
                    result["noise"], " of the value" if result["relative_noise"] else " " + world.output)]
        if result["unused"]:
            out.append("No role in the law: " + ", ".join(result["unused"]))
        if result["same_curve"]:
            out += ["", "Other forms that agree within 1% here. Some may be the same law rearranged; "
                    "this experiment cannot separate the rest:"] + ["- " + f for f in result["same_curve"]]
        if result["unresolved"]:
            out += ["", "Still open:"] + ["- " + f for f in result["unresolved"]]
        out += ["", "Evidence against rivals in the final test (20 or more rejects):"]
        out += ["- {}: {:.3g}".format(name, e) for name, e in result["evidence"].items()] or ["- none left to test"]
    out += ["", "Influence of each variable (0 = none): " + ", ".join(
        "{} {:.2f}".format(k, v) for k, v in result["influence"].items())]
    if result["refuted"]:
        out += ["", "Own theories refuted on the way:"] + ["- " + f for f in result["refuted"]]
    if isinstance(world, TableWorld):
        out += ["", "This is existing data, not a controlled experiment: the relation may not be causal."]
    out += ["", "Measurements: {}. Record: ledger.jsonl, {} entries, final hash {}".format(
        result["measurements"], len(ledger.entries), ledger.head[:16])]
    return "\n".join(out) + "\n"


def law_code(world: World, result: Dict[str, Any]) -> str:
    formula = Model.load(result["law"]).describe(world.names, 12).replace("^", "**")
    return ('"""Found by The Scientist. Valid for {}."""\nfrom math import cos, exp, log, sin, sqrt, tanh\n\n\n'
            "def law({}):\n    return {}\n").format(domain(world), ", ".join(world.names), formula)


def replicate(project: Project, cfg: Dict[str, Any], experiment_id: int) -> str:
    """Repeat the whole discovery with different measurements, then compare."""
    row = project.store.row("SELECT * FROM experiments WHERE id=?", (experiment_id,))
    run_dir = project.root / row["dir"]
    spec = json.loads((run_dir / "discovery.json").read_text(encoding="utf-8"))
    if spec["mode"] == "bench":
        _fail("Repeat a bench discovery yourself: scientist discover FILE --bench --seed 1")
    first = Ledger(run_dir / "ledger.jsonl").of("verdict")
    if not first:
        _fail("E{} is not finished".format(experiment_id))
    from ..tools import new_run
    new_id, new_dir = new_run(project, row["name"] + " (replication)", "replication-of-E{}".format(experiment_id),
                              spec["seed"] + 1000 + experiment_id, None)
    name = "table.csv" if spec["mode"] == "table" else "experiment.py"
    shutil.copyfile(str(run_dir / name), str(new_dir / name))
    spec["seed"] += 1000 + experiment_id
    (new_dir / "discovery.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    proceed(project, cfg, new_id)
    second = Ledger(new_dir / "ledger.jsonl").of("verdict")[0]
    a, b = first[0], second
    agree = a["verdict"] == b["verdict"] and a["verdict"] in ("law", "no_effect")
    if agree and a["verdict"] == "law":
        world = world_for(project, cfg, new_dir, spec, 0)
        pool = world.X if isinstance(world, TableWorld) else world.pool(np.random.default_rng(3), 1000)
        agree = same(Model.load(a["law"]), Model.load(b["law"]), pool, 0.05)
    project.store.log("replicate", original=experiment_id, rerun=new_id, agree=agree)
    if agree:
        project.store.update("experiments", experiment_id, reproduced=1)
        project.store.db.execute("UPDATE claims SET status='reproduced' WHERE experiment_id=? AND status='supported'",
                                 (experiment_id,))
    else:                                        # neither result may stand as a claim on its own
        project.store.db.execute("UPDATE claims SET status='disputed' WHERE experiment_id IN (?, ?)", (experiment_id, new_id))
        project.store.db.commit()
    lines = ["E{}: {}  {}".format(i, r["verdict"], r.get("formula", "")) for i, r in ((experiment_id, a), (new_id, b))]
    return "\n".join(lines + ["REPLICATED with fresh measurements." if agree else "NOT replicated."])


def consult(model, objective: str, names: List[str], output: str, limits) -> List[Tuple[str, str]]:
    """Ask a language model for candidate formulas. They compete on the same
    terms as every other hypothesis; the model has no say in the verdict."""
    ranges = ", ".join("{} in [{:g}, {:g}]".format(n, a, b) for n, (a, b) in zip(names, limits))
    reply = model.complete(
        "You propose scientific laws. Reply only with formulas, one per line, no other text.",
        [{"role": "user", "content": "Project: {}\nMeasured: {}\nVariables: {}\nGive up to 8 different formulas for {} "
          "that a scientist in this field would consider. Use + - * / ^ sin cos exp log sqrt tanh, the variable names, "
          "and letters such as A, B, K for unknown constants.".format(objective or "not stated", output, ranges, output)}])
    out = []
    for line in reply.splitlines():
        line = re.sub(r"^\s*(\d+[.)]|[-*])\s+", "", line.replace("`", "")).split("=")[-1].strip()
        try:
            parse(line, names)
        except ValueError:
            continue
        out.append((line, "language model"))
    return out[:8]
