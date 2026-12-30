"""Can the gap finder see the future? It reads only papers up to a year, ranks
pairs of concepts nobody had combined, and is scored on later papers."""
from __future__ import annotations

import collections
from pathlib import Path
from typing import Dict, List

import numpy as np

from .gaps import candidates, promise
from .reading import Field, bulk

TRAIN = ("perovskite solar cells", "gut microbiome", "reinforcement learning", "graphene",
         "urban heat island", "alzheimer disease")
TEST = ("lithium-ion battery", "coral bleaching", "image segmentation", "antibiotic resistance",
        "earthquake prediction", "photocatalysis")
PAST, FUTURE = ("2012-01-01", "2016-12-31"), ("2017-01-01", "2020-12-31")


def load(topic: str, cache: Path, most: int = 260):
    """(candidate pairs, features, labels). Label 1: later papers join the pair at
    least twice and at least three times as often as chance would, so two common
    words sharing an abstract do not count as a prediction come true."""
    field = Field(topic, bulk(topic, *PAST, 2, cache), most)
    found = candidates(field)
    known, later, alone = set(field.concepts), collections.Counter(), collections.Counter()
    papers = bulk(topic, *FUTURE, 2, cache)
    for paper in papers:
        present = sorted(set(field._phrases(paper["title"] + ". " + paper["abstract"])) & known)
        alone.update(present)
        later.update((a, b) for i, a in enumerate(present) for b in present[i + 1:])
    y = np.array([later[tuple(sorted(p))] >= max(2, 3 * alone[p[0]] * alone[p[1]] / len(papers))
                  for p in found["pairs"]], float)
    return found["pairs"], found["X"], y


def fit(sets) -> Dict[str, List[float]]:
    """Ridge logistic regression by Newton's method; each field weighs the same."""
    X = np.vstack([s[1] for s in sets])
    y = np.concatenate([s[2] for s in sets])
    w = np.concatenate([np.full(len(s[2]), 1 / len(s[2])) for s in sets])
    w *= len(y) / w.sum()
    centre, scale = X.mean(axis=0), X.std(axis=0)
    A = np.column_stack([np.ones(len(X)), (X - centre) / scale])
    b = np.zeros(A.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-A @ b))
        H = (A * (w * p * (1 - p))[:, None]).T @ A + np.diag([0] + [10.0] * (A.shape[1] - 1))
        b += np.linalg.solve(H, A.T @ (w * (y - p)) - np.array([0] + list(10.0 * b[1:])))
    return {"weights": b.tolist(), "centre": centre.tolist(), "scale": scale.tolist()}


def auc(score: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(score, kind="stable")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    values, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.bincount(inverse, ranks) / counts)[inverse]            # ties share a rank
    hits = y.sum()
    return float((ranks[y == 1].sum() - hits * (hits + 1) / 2) / (hits * (len(y) - hits)))


def precision(score: np.ndarray, y: np.ndarray, top: int) -> float:
    return float(y[np.argsort(-score, kind="stable")[:top]].mean())


def evaluate(topic: str, cache: Path) -> Dict[str, float]:
    """The shipped weights on one field, next to random and most-popular picks."""
    _, X, y = load(topic, cache)
    score, popular = promise(X), X[:, 0]
    return {"topic": topic, "pairs": len(y), "random": float(y.mean()), "auc": auc(score, y),
            "auc_popular": auc(popular, y), "top50": precision(score, y, 50), "top50_popular": precision(popular, y, 50),
            "top200": precision(score, y, 200), "top200_popular": precision(popular, y, 200)}
