"""Turn a chosen gap into a runnable experiment. The language model configures a
simulator that was checked against theory, or, if none fits, writes one. These
gates decide whether the result may be used."""
from __future__ import annotations

import ast
import re
import time
from inspect import getsource, signature
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from ..discovery.worlds import SimulationWorld, WorldError, read_spec
from ..models import clean
from .blocks import BLOCKS, CATALOGUE, WHOLE, WORDS, validate

ALLOWED = {"math", "random", "statistics", "itertools", "collections", "heapq", "numpy"}
SLOWEST = 4.0       # seconds per measurement

PROMPT = """You design computer experiments. Write ONE self-contained Python file that simulates a process step by step
so that a question can be answered by running it.

Rules:
- Line 1: a comment starting with "# QUESTION:" that states the question in one sentence.
- Line 2: a comment starting with "# MECHANISM:" that states what is simulated and from which known principles.
- VARIABLES = {"name": (low, high), ...}  with 2 to 4 continuous numeric inputs, written as plain numbers.
- OUTPUT = "name of the one number measured"
- CONTROLS = [({"name": value, ...}, low, high), ...]  with 2 or 3 settings, inside the ranges, whose result is already
  known from established theory: the output there must lie between low and high. Pick settings with clearly different
  known results, so that a broken simulation would fail. The low-high intervals must not overlap.
- def experiment(name, ...): takes exactly those inputs, returns one float.
- Simulate individual steps, agents, particles or time steps in a loop. NEVER compute the output from a formula that
  already contains the answer.
- Convert inputs to int inside the function where a count is needed.
- If chance is involved, average several runs inside the function so the output is steady.
- Each call must finish within 2 seconds. Only use: math, random, statistics, itertools, collections, heapq, numpy.
- No input, files, network, plots or printing.
Reply with only the Python file in one ``` block."""


WRITE = ("\nFirst narrow the open problem to one precise question about how a measurable output depends on the inputs. "
         "Then write the experiment that answers it.")

REVIEW = """You are a sceptical referee. You see an open problem and a simulation meant to study it. Look for a fatal flaw:
a coding error that breaks the mechanism, a missing process, a wrong update rule, or a simulation of something else.
Reply with only JSON: {"flaw": "one sentence, or empty if there is none", "fatal": true or false}"""


CHOOSE = """You plan computer experiments. You get an open research problem and a list of tested simulators. Choose the
simulator whose process matches the problem and decide what to vary, so that the feature that makes the problem open is
among the varied inputs.

Simulators:
{}

Reply with only JSON:
{{"simulator": "name", "vary": {{"input": [low, high], ...}}, "fixed": {{"input": value, ...}}, "output": "name",
"why": "one sentence: which part of the open problem this answers"}}
- vary 2 or 3 inputs. Stay inside the ranges shown. Inputs you do not mention keep the default shown.
- If no simulator contains the process in the problem, reply {{"simulator": "none", "why": "what is missing"}}.
Do not force a fit: "none" is a good answer when the key feature is missing."""

FIT = """You check whether a planned computer experiment can answer an open research problem.
Name the 1 to 3 things in the problem that are not understood: a cause, condition, theory or process, in the problem's own
words. Leave out the general topic. For each, say where it is in the experiment:
- the name of the varied input that is this very thing, not one that is merely related
- "measured" if it is the measured output
- "built in" if the simulated process contains it
- "missing" otherwise. A named theory, real data, or a process the experiment does not mention is "missing".
Example. Problem: "How altitude and training affect lung capacity is unclear." Varied inputs: altitude, age.
{"parts": [{"part": "altitude", "where": "altitude"}, {"part": "training", "where": "missing"},
{"part": "lung capacity", "where": "measured"}]}
Reply with only such JSON."""


class Rejected(Exception):
    pass


class NoBlock(Exception):
    """No tested simulator contains the process in question."""


def menu() -> str:
    out = []
    for name, entry in CATALOGUE.items():
        default = {k: p.default for k, p in signature(BLOCKS[name]).parameters.items()}
        out.append("{}: {}\n  inputs: {}\n  outputs: {}".format(
            name, entry["about"], "; ".join("{} [{:g} to {:g}, default {:g}] {}".format(
                k, low, high, default[k], WORDS[k]) for k, (low, high) in entry["ranges"].items()),
            "; ".join("{} ({})".format(o, WORDS[o]) for o in entry["outputs"])))
    return CHOOSE.format("\n".join(out))


def _named(given: Dict[str, Any], ranges: Dict[str, Any]) -> Dict[str, Any]:
    """Accept an input's description as its name: contacts_per_person is contacts.
    Only an exact match counts; nothing is guessed."""
    def plain(text: Any) -> str:
        return str(text).split(",")[0].strip().lower().replace(" ", "_")
    described = {plain(WORDS[k]): k for k in ranges}
    return {(k if k in ranges else described.get(plain(k), k)): v for k, v in given.items()}


def configure(reply: str) -> Dict[str, Any]:
    """Check the model's choice against the catalogue. Says exactly what is wrong."""
    from ..engine import extract_json
    try:
        plan = extract_json(clean(reply), dict)[0]
    except ValueError:
        raise Rejected("the reply is not the JSON object asked for")
    name = str(plan.get("simulator", "")).strip()
    why = " ".join(str(plan.get("why", "")).split())[:300]
    if name.lower() == "none":
        raise NoBlock(why or "no reason given")
    if name not in CATALOGUE:
        raise Rejected("there is no simulator '{}'; choose one of: {}, none".format(name[:40], ", ".join(CATALOGUE)))
    entry = CATALOGUE[name]
    ranges, vary, fixed = entry["ranges"], plan.get("vary"), plan.get("fixed") or {}
    if not isinstance(vary, dict) or not isinstance(fixed, dict):
        raise Rejected('"vary" must look like {"input": [low, high]} and "fixed" like {"input": value}')
    if not 1 <= len(vary) <= 3:
        raise Rejected("vary 2 or 3 inputs, not {}".format(len(vary)))
    vary, fixed = _named(vary, ranges), _named(fixed, ranges)
    for key in list(vary) + list(fixed):
        if key not in ranges:
            raise Rejected("{} has no input '{}'; its inputs are: {}".format(name, str(key)[:40], ", ".join(ranges)))
    fixed = {k: v for k, v in fixed.items() if k not in vary}
    chosen, settled, trimmed = {}, {}, []
    for key, span in vary.items():
        low, high = ranges[key]
        if key in WHOLE:
            raise Rejected("'{}' can be fixed but not varied".format(key))
        try:
            a, b = (float(v) for v in span)
        except (TypeError, ValueError):
            raise Rejected("the range of '{}' must be two numbers, [low, high]".format(key))
        if a < b and a < high and b > low and not low <= a < b <= high:     # partly outside: keep the part inside
            trimmed.append("{}: [{:g}, {:g}] trimmed to [{:g}, {:g}]".format(key, a, b, max(a, low), min(b, high)))
            a, b = max(a, low), min(b, high)
        if not low <= a < b <= high:
            raise Rejected("the range [{:g}, {:g}] of '{}' must rise and lie inside [{:g}, {:g}]".format(a, b, key, low, high))
        if b - a < 0.2 * (high - low):
            raise Rejected("the range [{:g}, {:g}] of '{}' is too narrow to show an effect; the simulator allows "
                           "[{:g}, {:g}]".format(a, b, key, low, high))
        chosen[key] = (a, b)
    for key, value in fixed.items():
        low, high = ranges[key]
        if isinstance(value, list) and len(value) == 1:      # a small model often writes [2] for 2
            value = value[0]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
            raise Rejected("the fixed value {} of '{}' must be a number inside [{:g}, {:g}]".format(
                str(value)[:20], key, low, high))
        settled[key] = float(value)
    if plan.get("output") not in entry["outputs"]:
        raise Rejected("{} has no output '{}'; choose one of: {}".format(
            name, str(plan.get("output"))[:40], ", ".join(entry["outputs"])))
    for key, p in signature(BLOCKS[name]).parameters.items():
        if key not in chosen:
            settled.setdefault(key, float(p.default))
    return {"simulator": name, "vary": chosen, "fixed": settled, "output": plan["output"], "why": why,
            "trimmed": trimmed}


def _join(items: List[str]) -> str:
    return ", ".join(items[:-1]) + " and " + items[-1] if len(items) > 1 else "".join(items)


def assemble(plan: Dict[str, Any]) -> str:
    """The experiment file. The question is worded from what is really varied and
    measured, not from what the model says it studies."""
    name, vary = plan["simulator"], plan["vary"]
    function = BLOCKS[name]
    return """# QUESTION: How does the {out} depend on the {inputs}?
# MECHANISM: {about}
# Held fixed: {fixed}
import math

import numpy as np

VARIABLES = {vary!r}
OUTPUT = {output!r}


{source}

def experiment({names}):
    return float({name}({arguments})[OUTPUT])
""".format(out=WORDS[plan["output"]].split(",")[0], inputs=_join([WORDS[k].split(",")[0] for k in vary]),
           about=" ".join(function.__doc__.split()),
           fixed=", ".join("{} = {:g}".format(k, v) for k, v in plan["fixed"].items()) or "nothing",
           vary=dict(vary), output=plan["output"], source=getsource(function), names=", ".join(vary), name=name,
           arguments=", ".join(["{0}={0}".format(k) for k in vary] +
                               ["{}={!r}".format(k, v) for k, v in plan["fixed"].items()]))


def proven(name: str) -> List[Dict[str, Any]]:
    """Run the simulator against theory on this computer, now."""
    out = []
    for case in validate(name):
        if not case["ok"]:
            raise Rejected("the simulator '{}' missed a known result on this computer: {}".format(name, case["basis"]))
        out.append({"setting": case["setting"], "low": case["expected"] - case["tolerance"],
                    "high": case["expected"] + case["tolerance"], "got": case["got"], "output": case["output"],
                    "basis": case["basis"]})
    return out


def relevant(model: Any, gap: str, plan: Dict[str, Any]) -> str:
    """Does this experiment contain what makes the problem open? The model says
    where each part of the problem is; the rule that decides is fixed: nothing
    missing, and at least one part varied. Returns the objection, or nothing."""
    from ..engine import extract_json
    text = "Problem: \"{}\"\nSimulated process: {}\nVaried inputs:\n{}\nMeasured output: {}".format(
        gap, " ".join(BLOCKS[plan["simulator"]].__doc__.split()),
        "\n".join("- {}: {}".format(k, WORDS[k]) for k in plan["vary"]), WORDS[plan["output"]])
    try:
        parts = extract_json(clean(model.complete(FIT, [{"role": "user", "content": text}])), dict)[0]["parts"]
        placed = [(" ".join(str(p["part"]).split())[:100], str(p["where"]).lower()) for p in parts]
    except (ValueError, KeyError, TypeError):
        return "the check gave no usable answer"          # no answer is not a yes
    missing, varied = [], False
    for part, where in placed:
        words = set(re.findall(r"\w+", where))
        if words & set(plan["vary"]) and "missing" not in words:
            varied = True
        elif not re.match(r"\W*(measured|built.in)", where):
            missing.append(part)
    if missing:
        return "the experiment leaves out: " + "; ".join(missing)
    return "" if varied else "the experiment varies nothing that makes the problem open"


def request(topic: str, option: Dict[str, Any], evidence: List[str]) -> str:
    gap = option["text"] or "no paper found connects '{}' with '{}'".format(option["a"], option["b"])
    return ("Field: {}\nOpen problem: {}\nRelated concepts: {}\nFrom the literature:\n{}\n\n"
            "Do not leave out the feature that makes the problem open.").format(
                topic, gap,
                ", ".join([option["a"], option["b"]] + option["bridges"]),
                "\n".join("- " + e[:300] for e in evidence[:4]) or "-")


def extract(reply: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", clean(reply), re.S)
    code = max(blocks, key=len) if blocks else clean(reply)
    if "def experiment" not in code:
        raise Rejected("the reply has no experiment(...) function")
    return code.strip() + "\n"


def inspect(code: str) -> Dict[str, str]:
    """Checks that need no execution."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise Rejected("syntax error on line {}: {}".format(exc.lineno, exc.msg))
    for node in ast.walk(tree):
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
            [node.module or ""] if isinstance(node, ast.ImportFrom) else []
        for name in names:
            if name.split(".")[0] not in ALLOWED:
                raise Rejected("import of '{}' is not allowed; use only {}".format(name, ", ".join(sorted(ALLOWED))))
    if not any(isinstance(n, (ast.For, ast.While)) for n in ast.walk(tree)):
        raise Rejected("it never simulates step by step (no loop), so it would only return a formula put in by hand")
    question = re.search(r"^#\s*QUESTION:\s*(.+)$", code, re.M)
    mechanism = re.search(r"^#\s*MECHANISM:\s*(.+)$", code, re.M)
    if not question or not mechanism:
        raise Rejected("the '# QUESTION:' and '# MECHANISM:' comment lines are missing")
    return {"question": question.group(1).strip(), "mechanism": mechanism.group(1).strip()}


def review(model: Any, gap: str, code: str) -> str:
    """A second, adversarial reading. Returns the fatal flaw, or nothing."""
    from ..engine import extract_json
    reply = model.complete(REVIEW, [{"role": "user", "content": "Open problem: {}\n\n```python\n{}```".format(gap, code)}])
    try:
        found = extract_json(clean(reply), dict)[0]
    except ValueError:
        return ""
    return str(found.get("flaw", ""))[:300] if found.get("fatal") is True else ""


def controls(code: str, names: List[str], limits: np.ndarray) -> List[Any]:
    """The known results the experiment promises to reproduce."""
    for node in ast.parse(code).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "CONTROLS":
            try:
                items = ast.literal_eval(node.value)
                out = [([float(point[n]) for n in names], float(low), float(high)) for point, low, high in items]
            except (ValueError, TypeError, KeyError):
                raise Rejected('CONTROLS must be a plain list of ({"name": value for every input}, low, high)')
            break
    else:
        raise Rejected("CONTROLS is missing: give at least 2 settings whose result is known from theory")
    if len(out) < 2:
        raise Rejected("give at least 2 CONTROLS")
    for x, low, high in out:
        if low >= high:
            raise Rejected("each control needs low < high")
        for name, v, (a, b) in zip(names, x, limits):
            if not a - 1e-9 <= v <= b + 1e-9:
                raise Rejected("a control uses {}={:g}, outside its range [{:g}, {:g}] in VARIABLES".format(name, v, a, b))
    spans = sorted((low, high) for _, low, high in out)
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        raise Rejected("the control intervals overlap, so they cannot expose a broken simulation; "
                       "choose settings with clearly different known results")
    return out


def trial(root: Path, folder: Path, code: str, cfg: Dict[str, Any], tested: bool = False) -> Dict[str, Any]:
    """Run it a few times in the sandbox before trusting it with a budget.
    tested: a simulator from the catalogue, whose controls are checked by proven()."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "experiment.py").write_text(code, encoding="utf-8")
    world = None
    try:
        spec, _, _ = read_spec(folder / "experiment.py")
        if not 1 <= len(spec) <= 5:
            raise Rejected("use 2 to 4 variables")
        world = SimulationWorld(root, folder, 20, cfg["code_memory_mb"])
        known = [] if tested else controls(code, world.names, world.limits)
        points = world.from_unit(np.vstack([np.random.default_rng(0).random((5, len(spec))),
                                            np.zeros(len(spec)), np.ones(len(spec))]))

        def measure(x):
            began = time.time()
            y = world.measure(x)
            setting = ", ".join("{}={:g}".format(n, v) for n, v in zip(world.names, x))
            if y is None:
                raise Rejected("it failed at {}: {}".format(
                    setting, getattr(world, "error", "") or "crashed, timed out or gave a non-finite value"))
            if time.time() - began > SLOWEST:
                raise Rejected("one measurement took {:.0f} s at {}; make it faster".format(time.time() - began, setting))
            return y

        values = [measure(x) for x in points]
        if len({round(v, 9) for v in values}) < 3:
            raise Rejected("the output barely changes with the inputs: {}".format(values))
        # Chance must not drown the effect: compare the change between settings
        # with the scatter when the same setting is repeated.
        table = np.array([values] + [[measure(x) for x in points] for _ in range(3)])
        noise = float(np.mean(table.var(axis=0, ddof=1)))
        signal = float(table.mean(axis=0).var(ddof=1))
        if signal < 9 * noise:               # an effect of at least 3 standard deviations
            raise Rejected("chance drowns the effect: repeating the same setting changes the output about as much as "
                           "changing the inputs. " + ("Vary wider ranges or measure another output" if tested else
                                                      "Average many more runs, or fix the mechanism"))
        checked = []
        for x, low, high in known:
            y = float(np.mean([measure(np.array(x)) for _ in range(3)]))
            setting = ", ".join("{}={:g}".format(n, v) for n, v in zip(world.names, x))
            if not low <= y <= high:
                raise Rejected("a control failed: at {} theory expects {:g} to {:g}, but the simulation gives {:.4g}. "
                               "Find the error in the simulation or in the stated theory".format(setting, low, high, y))
            checked.append({"setting": setting, "low": low, "high": high, "got": y})
        return {"controls": checked, "signal_to_noise": round(min(np.sqrt(signal / max(noise, 1e-300)), 1e6), 1)}
    except (WorldError, TypeError, ValueError) as exc:
        raise Rejected(str(exc))
    finally:
        if world is not None:
            world.close()
