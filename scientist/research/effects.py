"""Answers that need no formula: which inputs raise or lower the output, how well
it can be predicted, and which settings are best. Every statement is committed
first and then tested on fresh measurements."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from ..discovery.ledger import Ledger
from ..discovery.surrogate import Surrogate
from ..discovery.worlds import SimulationWorld, World, WorldError

PAIRS = 12          # contrasts per input: one input moves from low to high, the rest stay
FRESH = 24          # settings nobody has measured, for testing predictions


def plan(run_dir: Path, seed: int) -> Dict[str, Any]:
    """Fit the measurements already made and commit to statements about new ones."""
    ledger = Ledger(run_dir / "ledger.jsonl")
    opened = ledger.of("open")[0]
    names, limits = opened["variables"], np.array(opened["limits"])
    seen = [e for e in ledger.of("observe") if e["y"] is not None]
    X, y = np.array([e["x"] for e in seen]), np.array([e["y"] for e in seen])
    shape = World(names, limits, opened["output"])        # ranges and scales only
    model = Surrogate(shape.limits, shape.log_axes).fit(X, y)
    rng = np.random.default_rng([seed, 11])
    crowd = shape.from_unit(rng.random((400, len(names))))
    directions = {}
    for i, name in enumerate(names):
        low, high = crowd.copy(), crowd.copy()
        low[:, i], high[:, i] = limits[i]
        change = model.predictive(high)[0] - model.predictive(low)[0]
        up = float(np.mean(change > 0))
        directions[name] = "raises" if up >= 0.9 else "lowers" if up <= 0.1 else "mixed"
    fresh = shape.from_unit(rng.random((FRESH, len(names))))
    grid = np.vstack([crowd, shape.from_unit(np.round(rng.random((200, len(names))) * 2) / 2)])
    guess = model.predictive(grid)[0]
    return {"names": names, "output": opened["output"], "limits": limits.tolist(), "seed": seed,
            "directions": directions, "learned_from": len(y),
            "points": fresh.tolist(), "predicted": model.predictive(fresh)[0].tolist(),
            "largest": grid[int(np.argmax(guess))].tolist(), "smallest": grid[int(np.argmin(guess))].tolist()}


def test(root: Path, folder: Path, code: str, made: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Measure, and say which committed statements held."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "experiment.py").write_text(code, encoding="utf-8")
    world = SimulationWorld(root, folder, cfg["code_timeout"], cfg["code_memory_mb"], made["seed"])
    names, limits = made["names"], np.array(made["limits"])

    def measure(x) -> float:
        y = world.measure(np.array(x, float))
        if y is None:
            raise WorldError("a measurement failed: {}".format(getattr(world, "error", "") or "no value"))
        return y

    try:
        rng = np.random.default_rng([made["seed"], 12])
        effects = []
        for i, name in enumerate(names):
            changes = []
            for x in world.from_unit(rng.random((PAIRS, len(names)))):
                low, high = x.copy(), x.copy()
                low[i], high[i] = limits[i]
                changes.append(measure(high) - measure(low))
            said, moved = made["directions"][name], [c for c in changes if abs(c) > 1e-12]
            right = sum((c > 0) == (said == "raises") for c in moved)
            effects.append({"input": name, "said": said, "right": right, "moved": len(moved), "pairs": PAIRS,
                            # 8 or more contrasts, at most one against: chance does this in under 4% of cases
                            "held": said != "mixed" and len(moved) >= 8 and right >= len(moved) - 1,
                            "median": float(np.median(changes)), "least": min(changes), "most": max(changes)})
        actual = np.array([measure(x) for x in made["points"]])
        error = actual - np.array(made["predicted"])
        spread = float(np.var(actual))
        best = {}
        for word, sign in (("largest", 1), ("smallest", -1)):
            value = float(np.mean([measure(made[word]) for _ in range(3)]))
            best[word] = {"settings": dict(zip(names, made[word])), "value": value,
                          "held": bool(np.all(sign * (value - actual) >= -0.02 * np.ptp(actual)))}
        return {"effects": effects, "explained": float(1 - np.mean(error ** 2) / spread) if spread > 0 else 0.0,
                "typical_error": float(np.median(np.abs(error))), "range": [float(actual.min()), float(actual.max())],
                "fresh": FRESH, "best": best, "learned_from": made["learned_from"]}
    finally:
        world.close()


def held(result: Dict[str, Any]) -> bool:
    return any(e["held"] for e in result["effects"])


def sentences(result: Dict[str, Any], output: str, words: Callable[[str], str]) -> List[str]:
    out = []
    for e in result["effects"]:
        if e["held"]:
            out.append("Raising {} across its range {} {}: committed beforehand, right in {} of {} fresh comparisons "
                       "(median change {:+.3g}).".format(words(e["input"]), e["said"], output, e["right"], e["moved"], e["median"]))
        else:
            out.append("The effect of {} has no direction this test could confirm (change from {:+.3g} to {:+.3g}, "
                       "depending on the other inputs or chance).".format(words(e["input"]), e["least"], e["most"]))
    return out


def solution(result: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Only the settings that beat every fresh random setting."""
    return {k: v for k, v in result["best"].items() if v["held"]} if result else {}
