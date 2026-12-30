"""Decisions by explicit calculation. Each one records the options, the numbers,
the reason, and how easily the choice would have gone the other way."""
from __future__ import annotations

import re
from typing import Any, Dict, List

import numpy as np

FACTORS = ("promise", "openness", "answerable", "evidence", "meaning")

COMPUTABLE = re.compile(r"\b(simulat\w*|numerical\w*|equations?|algorithms?|computational\w*|theoretical\w*|"
                        r"mathematical\w*|stochastic|monte carlo|optimi[sz]ation|neural networks?|dynamics|"
                        r"analytical\w*|network models?|agent-based|differential)\b", re.I)
PHYSICAL = re.compile(r"\b(patients?|mice|mouse|rats?|clinical\w*|cells?|in vivo|in vitro|cohort|participants|"
                      r"synthesi[sz]ed|fabricat\w*|specimens?|field measurements?|surveys?|assays?|trials?|"
                      r"questionnaires?|spectroscop\w*|tissue|blood)\b", re.I)


def computable(texts: List[str]) -> float:
    """Share of the surrounding papers that work by calculation: a proxy for
    whether this computer could answer the question."""
    yes = sum(bool(COMPUTABLE.search(t)) and not PHYSICAL.search(t) for t in texts)
    return (yes + 1) / (len(texts) + 2)


JUDGE = """You are an experienced scientist judging candidate research gaps. Score each numbered candidate twice, 0 to 10:
- meaning: 0 = two terms side by side, a synonym, vague, or already obvious; 10 = a specific, important open question.
- testable: 10 = a computer simulation from known principles could answer it; 0 = needs patients, animals or a laboratory.
Use the whole scale and be critical. Reply with only a JSON array of [number, meaning, testable], one per candidate:
[[1, 3, 8], [2, 7, 5]]"""


def judged(model: Any, topic: str, options: List[Dict[str, Any]], size: int = 8) -> List[Dict[str, Any]]:
    """A language model reads each candidate and supplies two numbers. The
    choice itself is still calculated."""
    from ..engine import extract_json
    from ..models import clean
    out: List[Dict[str, Any]] = [{"meaning": None, "testable": None} for _ in options]
    for start in range(0, len(options), size):
        lines = ["{}. {}".format(n, o["text"][:350] if o["kind"] == "stated" else
                                 "How are {} and {} related?".format(o["a"], o["b"]))
                 for n, o in enumerate(options[start:start + size], 1)]
        reply = model.complete(JUDGE, [{"role": "user", "content": "Field: {}\n\n{}".format(topic, "\n".join(lines))}])
        try:
            items = extract_json(clean(reply), list)[0]
        except ValueError:
            continue
        for item in items:
            if (isinstance(item, list) and len(item) == 3 and all(type(v) in (int, float) for v in item)
                    and 1 <= item[0] <= len(lines) and 0 <= item[1] <= 10 and 0 <= item[2] <= 10):
                out[start + int(item[0]) - 1] = {"meaning": float(item[1]), "testable": float(item[2])}
    return out


def choose(options: List[Dict[str, Any]], seed: int = 0) -> Dict[str, Any]:
    """Pick the option with the highest product of its factors (each 0 to 1).
    `robust` is how often it still wins when the weights are disturbed."""
    S = np.log(np.clip([[o[f] for f in FACTORS] for o in options], 1e-6, 1))
    utility = S.sum(axis=1)
    best = int(np.argmax(utility))
    weights = np.exp(np.random.default_rng(seed).normal(0, 0.5, (2000, len(FACTORS))))
    robust = float(np.mean(np.argmax(weights @ S.T, axis=1) == best))
    for option, value in zip(options, utility):
        option["utility"] = float(np.exp(value))
    others = [i for i in np.argsort(-utility) if i != best]
    reason = "the only option left"
    if others:
        gap = S[best] - S[others[0]]
        strong, weak = int(np.argmax(gap)), int(np.argmin(gap))
        reason = "beats '{}' mainly on {} ({:.2f} against {:.2f})".format(
            options[others[0]]["label"], FACTORS[strong], options[best][FACTORS[strong]],
            options[others[0]][FACTORS[strong]])
        if gap[weak] < -0.1:
            reason += ", despite lower {}".format(FACTORS[weak])
    return {"choice": best, "robust": robust, "reason": reason}


def next_step(verdict: str, replicated: Any) -> Dict[str, str]:
    """What a result calls for. A formula counts only after an independent repeat;
    without one, the question may still have an answer that needs no formula."""
    if verdict == "law" and replicated is None:
        return {"action": "replicate", "reason": "one positive result is not enough to believe it"}
    return {"action": "test_effects", "reason": {
        "law": "an independent repeat agreed; now test its direction and best settings directly" if replicated else
               "an independent repeat disagreed, so the formula is dropped; test directions and best settings instead",
        "underdetermined": "several formulas fit, so none is claimed; test directions and best settings instead",
        "no_effect": "silence is not yet a finding; test each input directly",
    }.get(verdict, "no formula survived; test directions and best settings instead")}
