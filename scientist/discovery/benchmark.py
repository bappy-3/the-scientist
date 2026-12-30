"""Can the kernel rediscover known laws, and does it stay silent when there is
nothing to find? 'dev' was used while building the kernel. 'heldout' was written
before its first run and not used for tuning."""
from __future__ import annotations

import json
import math
import multiprocessing
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np

from .expr import Model
from .kernel import Discovery
from .ledger import Ledger
from .worlds import FunctionWorld

LOG, EXP, SIN, SQRT = math.log, math.exp, math.sin, math.sqrt


def _wobble(x):
    for _ in range(6):
        x = 3.9 * x * (1 - x)
    return x


# name: (kind, limits, noise as a share of the output's spread, function)
# kind: law = has a formula; null = pure noise; wild = no simple formula
DEV = {
    "gravity": ("law", dict(m1=(1, 10), m2=(1, 10), r=(1, 10)), .02, lambda m1, m2, r: 6.67 * m1 * m2 / r ** 2),
    "enzyme inhibition": ("law", dict(s=(.1, 10), i=(0, 5), junk=(0, 1)), .02,
                          lambda s, i, junk: 3 * s / (2 * (1 + i / 1.5) + s)),
    "arrhenius": ("law", dict(T=(250, 500), c=(.1, 2)), .02, lambda T, c: 50 * c * EXP(-1200 / T)),
    "damped wave": ("law", dict(t=(0, 8)), .03, lambda t: 2 * EXP(-.4 * t) * math.cos(3 * t)),
    "projectile": ("law", dict(v=(5, 40), a=(.1, 1.4)), .02, lambda v, a: v * v * SIN(2 * a) / 9.81),
    "cooling": ("law", dict(t=(0, 30), T0=(40, 90)), .02, lambda t, T0: 20 + (T0 - 20) * EXP(-.12 * t)),
    "null 2": ("null", dict(a=(0, 8), b=(0, 1)), 1, lambda a, b: 0.0),
    "nested wave": ("wild", dict(a=(0, 8), b=(0, 2)), .02, lambda a, b: SIN(3 * a + 2 * SIN(5 * b)) + (a > 4) * b),
}
HELDOUT = {
    "kepler": ("law", dict(a=(.3, 30), M=(.5, 3)), .02, lambda a, M: SQRT(a ** 3 / M)),
    "ideal gas": ("law", dict(n=(.5, 3), T=(200, 500), V=(5, 50), color=(0, 1)), .02,
                  lambda n, T, V, color: 8.314 * n * T / V),
    "radiation": ("law", dict(A=(.1, 2), T=(3, 10), E=(1, 6)), .02, lambda A, T, E: .0567 * A * (T ** 4 - E ** 4)),
    "resistors": ("law", dict(a=(1, 50), b=(1, 50)), .02, lambda a, b: a * b / (a + b)),
    "hill": ("law", dict(x=(.1, 10)), .02, lambda x: 5 * x * x / (4 + x * x)),
    "logistic growth": ("law", dict(t=(0, 12)), .02, lambda t: 10 / (1 + 25 * EXP(-.8 * t))),
    "drag": ("law", dict(rho=(.5, 1.5), v=(1, 40), A=(.1, 2), hue=(0, 1)), .02,
             lambda rho, v, A, hue: .5 * .47 * rho * v * v * A),
    "capacitor": ("law", dict(t=(0, 5), R=(1, 5), C=(.2, 2)), .02, lambda t, R, C: 5 * (1 - EXP(-t / (R * C)))),
    "nernst": ("law", dict(T=(250, 350), p=(1, 100), q=(1, 100)), .02, lambda T, p, q: 80 + .0862 * T * LOG(p / q)),
    "pendulum": ("law", dict(L=(.1, 3), g=(1.6, 25), m=(.1, 5)), .02, lambda L, g, m: 2 * math.pi * SQRT(L / g)),
    "van der waals": ("law", dict(T=(250, 400), V=(.1, 2)), .02,
                      lambda T, V: .0831 * T / (V - .04) - 3.6 / V ** 2),
    "lorentz factor": ("law", dict(v=(0, .95)), .02, lambda v: 1 / SQRT(1 - v * v)),
    "allometry": ("law", dict(m=(.02, 500)), .02, lambda m: 3.4 * m ** .74),
    "absorption": ("law", dict(I=(1, 10), c=(0, 3), L=(.1, 2)), .02, lambda I, c, L: I * EXP(-.7 * c * L)),
    "competitive adsorption": ("law", dict(a=(.1, 10), b=(.1, 10)), .02, lambda a, b: .8 * a / (1 + .8 * a + .3 * b)),
    "diffusion": ("law", dict(t=(.1, 10), D=(.1, 5)), .02, lambda t, D: SQRT(2 * D * t)),
    "null 1": ("null", dict(a=(0, 1)), 1, lambda a: 0.0),
    "null 3": ("null", dict(a=(0, 1), b=(1, 100), c=(-5, 5)), 1, lambda a, b, c: 0.0),
    "null 4": ("null", dict(a=(0, 1), b=(1, 100), c=(-5, 5), d=(0, 9)), 1, lambda a, b, c, d: 7.0),
    "null offset": ("null", dict(a=(1, 2), b=(1, 2)), 1, lambda a, b: 100.0),
    "chaotic map": ("wild", dict(x=(.05, .95)), .02, _wobble),
    "threshold": ("wild", dict(x=(0, 10), y=(0, 10)), .02,
                  lambda x, y: 3.0 if (x > 6.2) != (y > 3.7) else abs(x - 5) * .3),
    "stripes": ("wild", dict(x=(0, 10), y=(0, 10)), .02, lambda x, y: float(int(x * 1.7) * 7 + int(y * 2.3) * 3) % 5),
    "folded": ("wild", dict(x=(0, 5), y=(0, 5)), .02, lambda x, y: math.tanh(SIN(x * y) * 4) + SIN(7 * SQRT(x))),
}
SUITES = {"dev": DEV, "heldout": HELDOUT}


def _values(function, X) -> np.ndarray:
    return np.array([function(*map(float, x)) for x in X])


def trial(job: Tuple[str, str, int, str, int]) -> Dict[str, Any]:
    suite, name, seed, design, budget = job
    kind, variables, share, function = SUITES[suite][name]
    names, limits = list(variables), list(variables.values())
    probe = FunctionWorld(names, limits, function)
    rng = np.random.default_rng([99, seed])
    X = probe.from_unit(rng.random((1500, len(names))))
    truth = _values(function, X)
    noise = share * (np.std(truth) if kind != "null" else 1.0)
    world = FunctionWorld(names, limits, function, noise, seed=seed + 50)
    began = time.time()
    result = Discovery(world, Ledger(), budget, seed, design=design).run()
    out = {"name": name, "kind": kind, "seed": seed, "design": design, "verdict": result["verdict"],
           "formula": result.get("formula"), "measurements": result["measurements"],
           "seconds": round(time.time() - began, 1), "error": None, "outside": None}
    if result["verdict"] in ("law", "underdetermined"):
        law = Model.load(result["law"])
        if kind != "null":
            out["error"] = float(np.sqrt(np.mean((law.predict(X) - truth) ** 2)) / np.std(truth))
        if kind == "law":                             # beyond the range it ever saw
            low, high = np.array(limits, float).T
            far = high + (high - low) * rng.uniform(0, .5, (500, len(names)))
            if name == "lorentz factor":
                far = rng.uniform(.95, .99, (500, 1))
            true_far = _values(function, far)
            out["outside"] = float(np.median(np.abs(law.predict(far) / true_far - 1)))
    claimed = result["verdict"] == "law"
    good = out["error"] is not None and out["error"] <= .05
    out["found"] = kind == "law" and claimed and good
    out["false_claim"] = claimed and (kind == "null" or not good)
    return out


def summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    laws = [r for r in rows if r["kind"] == "law"]
    other = [r for r in rows if r["kind"] != "law"]
    found = [r for r in laws if r["found"]]
    return {"laws": len(laws), "found": len(found),
            "extrapolates": sum(r["outside"] is not None and r["outside"] < .1 for r in found),
            "nothing_to_find": len(other), "correctly_silent": sum(r["verdict"] != "law" for r in other),
            "false_claims": sum(r["false_claim"] for r in rows), "runs": len(rows),
            "median_measurements": float(np.median([r["measurements"] for r in found])) if found else None,
            "median_seconds": float(np.median([r["seconds"] for r in rows]))}


def run(suite: str = "heldout", seeds: int = 1, designs=("active",), budget: int = 80, workers: int = 0,
        say=print, first_seed: int = 0) -> List[Dict[str, Any]]:
    jobs = [(suite, name, first_seed + s, design, budget) for design in designs for s in range(seeds)
            for name in SUITES[suite]]
    for variable in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"                    # one core per worker, inherited by spawn
    rows = []
    with multiprocessing.get_context("spawn").Pool(workers or os.cpu_count() or 1) as pool:
        for row in pool.imap_unordered(trial, jobs):
            rows.append(row)
            mark = "FALSE CLAIM" if row["false_claim"] else "found" if row["found"] else \
                "missed" if row["kind"] == "law" else "ok"
            say("{:<12}{:<24}{:<7}{:<16}{:>3} meas {:>5.0f}s  {}".format(
                mark, row["name"], row["design"], row["verdict"], row["measurements"], row["seconds"],
                (row["formula"] or "")[:90]))
    for design in designs:
        say("{} design: {}".format(design, json.dumps(summary([r for r in rows if r["design"] == design]))))
    return rows
