"""Find what a field has not connected yet, and estimate which gaps matter.

A gap is a pair of concepts, each established in the field, that no paper read
so far puts together. Its promise is the probability, learned from history,
that researchers go on to study the pair."""
from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np

from .reading import STOP, Field, _singular, _tokens

FEATURES = ("popularity", "popularity squared", "imbalance", "shared neighbours", "context similarity", "meaning",
            "meaning squared", "meaning x popularity", "strongest bridge", "recent growth", "stated as open")
# Fitted by `backtest.fit` on six fields (papers to 2016, outcomes 2017-2020).
WEIGHTS = np.array([-5.3609, 1.8265, -0.88156, 0.042739, -0.15613, 0.44479, -0.052422, 0.057473, 0.12103,
    -0.014957, 0.084933, 0.038822])
CENTRE = np.array([3.7177, 14.45, 0.56817, 0.11217, 0.13378, 0.019375, 0.0034662, 0.069416, 0.62724, 1.0216, 0.03498])
SCALE = np.array([0.79303, 6.2756, 0.51114, 0.091533, 0.082801, 0.055595, 0.0065363, 0.21072, 0.68489, 0.24661,
    0.084435])


def embed(field: Field, size: int = 60) -> np.ndarray:
    """How alike two concepts are in meaning, from the words around them.
    Positive pointwise mutual information, reduced by SVD (latent semantics)."""
    vocabulary: Dict[str, int] = {}
    documents = []
    for paper in field.papers:
        words = {_singular(t) for t in _tokens(paper["title"] + ". " + paper["abstract"])
                 if t not in STOP and len(t) > 2 and t[0].isalpha()}
        documents.append([vocabulary.setdefault(w, len(vocabulary)) for w in words])
    D = np.zeros((len(documents), len(vocabulary)))
    for i, found in enumerate(documents):
        D[i, found] = 1
    D = D[:, D.sum(axis=0) >= 3]
    M = np.zeros((len(field.concepts), len(documents)))
    for i, c in enumerate(field.concepts):
        M[i, field.where[c]] = 1
    C = M @ D
    chance = C.sum(axis=1, keepdims=True) * C.sum(axis=0) / max(C.sum(), 1)
    with np.errstate(all="ignore"):
        P = np.maximum(np.nan_to_num(np.log(C / chance), neginf=0), 0)
    U, S, _ = np.linalg.svd(P, full_matrices=False)
    E = U[:, :size] * np.sqrt(S[:size])
    E /= np.maximum(np.sqrt((E ** 2).sum(axis=1, keepdims=True)), 1e-9)
    return E @ E.T


def candidates(field: Field) -> Dict[str, Any]:
    """Every unconnected pair with its features."""
    names, n = field.concepts, len(field.concepts)
    together = np.zeros((n, n))
    index = {c: i for i, c in enumerate(names)}
    for (a, b), count in field.together.items():
        together[index[a], index[b]] = together[index[b], index[a]] = count
    frequency = np.array([field.frequency[c] for c in names], float)
    linked = together > 0
    degree = np.maximum(linked.sum(axis=1), 1)
    shared = (linked / degree) @ linked.T
    expected = np.outer(frequency, frequency) / max(len(field.papers), 1)
    context = np.log1p(together / np.maximum(expected, 1e-9))
    length = np.maximum(np.sqrt((context ** 2).sum(axis=1)), 1e-9)
    similar = (context @ context.T) / np.outer(length, length)
    lift = together / np.maximum(expected, 1e-9)
    solid = np.where(together >= 2, np.log1p(lift), 0)
    bridge = np.array([np.minimum(solid[i], solid).max(axis=1) for i in range(n)])
    meaning = embed(field)
    years = np.array([p["year"] or 0 for p in field.papers])
    recent = years >= np.quantile(years, 0.6)
    growth = np.array([(recent[field.where[c]].sum() + 1) / (len(field.where[c]) + 2) for c in names])
    stated = np.zeros(n)
    for gap in field.stated_gaps():
        for c in gap["concepts"]:
            stated[index[c]] += gap["weight"]
    stated = stated / frequency
    words = [{x for w in c.split(" ") for x in [w] + w.split("-")} for c in names]
    pairs, rows = [], []
    log = np.log(frequency)
    for i in range(n):
        for j in range(i + 1, n):
            if together[i, j] or words[i] & words[j]:       # known link, or the same thing twice
                continue
            pairs.append((names[i], names[j]))
            pop, near = log[i] + log[j], meaning[i, j]
            rows.append((pop, pop ** 2, abs(log[i] - log[j]), math.log1p(shared[i, j]), similar[i, j], near,
                         near ** 2, near * pop, bridge[i, j], growth[i] + growth[j], stated[i] + stated[j]))
    return {"pairs": pairs, "X": np.array(rows).reshape(-1, len(FEATURES))}


def promise(X: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(((X - CENTRE) / SCALE) @ WEIGHTS[1:] + WEIGHTS[0])))


def stated(field: Field, year: int, most: int = 8) -> List[Dict[str, Any]]:
    """Open problems in researchers' own words, the freshest and firmest first.
    One that its own paper goes on to study counts for much less."""
    found = []
    for gap in field.stated_gaps():
        if len(gap["concepts"]) < 2 or len(gap["text"]) > 450:
            continue
        fresh = math.exp(-max(year - gap["year"], 0) / 6)
        gap["promise"] = gap["weight"] * (0.3 if gap["closed"] else 1.0)
        gap["fresh"] = fresh
        found.append(gap)
    found.sort(key=lambda g: -g["promise"] * g["fresh"])
    out: List[Dict[str, Any]] = []
    for gap in found:
        if any(o["paper"] == gap["paper"] or o["text"][:80] == gap["text"][:80] or len(set(o["concepts"]) & set(gap["concepts"])) > 2 for o in out):
            continue
        out.append(gap)
        if len(out) == most:
            break
    return out


def bridges(field: Field, a: str, b: str, most: int = 4) -> List[str]:
    """Concepts already studied with both sides: the reason to expect a link."""
    scored = [(min(field.pair(a, c), field.pair(b, c)) / math.sqrt(field.frequency[c]), c)
              for c in field.concepts if c not in (a, b) and field.pair(a, c) and field.pair(b, c)]
    return [c for _, c in sorted(scored, reverse=True)[:most]]
