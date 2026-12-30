"""Hypothesis search.

A library of candidate terms is evaluated in bulk, models are grown by an
orthogonal beam search, and the best are polished by nonlinear least squares.
The score is -2 log likelihood + BIC + description length, so a longer formula
must earn its extra symbols."""
from __future__ import annotations

import itertools
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .expr import NODE_COST, Model, evaluate, size

FLOOR = 1e-4        # relative precision beyond which fit improvements do not count
EXPONENTS = (1, 2, -1, -2, 0.5, -0.5, 3, -3, 1.5, -1.5)
FEW = (1, 2, -1, -2, 0.5, -0.5)


def _power(i: int, p: float):
    return ("x", i) if p == 1 else ("^", ("x", i), ("n", float(p)))


def _product(nodes):
    out = nodes[0]
    for node in nodes[1:]:
        out = ("*", out, node)
    return out


def _monomials(d: int):
    for count in range(1, min(d, 4) + 1):
        for active in itertools.combinations(range(d), count):
            for powers in itertools.product(EXPONENTS if count <= 2 else FEW, repeat=count):
                yield _product([_power(i, p) for i, p in zip(active, powers)])


def _inner(d: int):
    """Arguments for nonlinear functions."""
    for i in range(d):
        yield ("x", i)
        yield ("^", ("x", i), ("n", -1.0))
        if d <= 5:
            yield ("^", ("x", i), ("n", 2.0))
    for i, j in itertools.combinations(range(d), 2):
        yield ("*", ("x", i), ("x", j))
        yield ("/", ("x", i), ("x", j))
        yield ("/", ("x", j), ("x", i))
        yield ("+", ("x", i), ("x", j))
        yield ("-", ("x", i), ("x", j))
        if d <= 5:
            yield ("+", ("^", ("x", i), ("n", 2.0)), ("^", ("x", j), ("n", 2.0)))


class Library:
    """Rows are candidate terms evaluated at the data points. Terms with a
    nonlinear parameter appear once per grid value."""

    def __init__(self, X: np.ndarray, limits: np.ndarray):
        n, d = X.shape
        P = ("p", 0)
        nodes, thetas, rows = [], [], []

        def add(node, theta, values):
            if np.all(np.isfinite(values)):
                nodes.append(node)
                thetas.append(theta)
                rows.append(values)

        rng = np.random.default_rng(0)
        probe = limits[:, 0] + rng.random((200, d)) * (limits[:, 1] - limits[:, 0])
        with np.errstate(all="ignore"):
            for node in _monomials(d):
                add(node, (), evaluate(node, X, ()))
            outer = [None] + [_power(i, p) for i in range(d) for p in ((1, -1, 2, -2) if d <= 4 else (1, -1))]
            outer_values = [None if o is None else evaluate(o, X, ()) for o in outer]
            for u in _inner(d):
                v, span_values = evaluate(u, X, ()), evaluate(u, probe, ())
                if not np.all(np.isfinite(v)) or not np.all(np.isfinite(span_values)):
                    continue
                low, high = span_values.min(), span_values.max()
                span, top = max(high - low, 1e-12), max(abs(low), abs(high), 1e-12)
                forms = []
                for t in np.arange(0.5, 32, 0.75) / span:
                    forms += [(("sin", ("*", P, u)), t, np.sin(t * v)), (("cos", ("*", P, u)), t, np.cos(t * v))]
                for t in np.geomspace(0.2, 30, 12) / span:
                    forms += [(("exp", ("*", P, u)), -t, np.exp(-t * (v - low))),
                              (("tanh", ("*", P, u)), t, np.tanh(t * v))]
                    if t * span < 12:
                        forms.append((("exp", ("*", P, u)), t, np.exp(t * (v - high))))
                if low >= 0:
                    for t in np.geomspace(0.01, 10, 14) * top:
                        forms += [(("/", ("n", 1.0), ("+", P, u)), t, 1 / (t + v)),
                                  (("log", ("+", P, u)), t, np.log(t + v)),
                                  (("sqrt", ("+", P, u)), t, np.sqrt(t + v))]
                    if u[0] == "x":
                        for t in (-1.7, -1.3, -0.75, -0.3, 0.3, 0.75, 1.3, 1.7, 2.5):
                            forms.append((("^", u, P), t, v ** t))
                if low > 0:
                    forms.append((("log", u), None, np.log(v)))
                if u[0] != "x":
                    for p in (-2, -1, -0.5, 0.5, 2):
                        forms.append((("^", u, ("n", float(p))), None, v ** p))
                    forms.append((u, None, v))
                for node, t, values in forms:
                    theta = () if t is None else (float(t),)
                    for o, ov in zip(outer, outer_values):
                        if o is None:
                            add(node, theta, values)
                        elif d <= 5 or u[0] == "x":
                            add(("*", o, node), theta, values * ov)
            Q = ("p", 1)
            for i in range(d):                       # damped or modulated waves
                for j in range(d if d <= 3 else 1):
                    j = j if d <= 3 else i
                    wi = limits[i, 1] - limits[i, 0]
                    wj = limits[j, 1] - limits[j, 0]
                    for a in np.geomspace(0.4, 8, 6) / wi:
                        decay = np.exp(-a * (X[:, i] - limits[i, 0]))
                        for b in np.arange(1.0, 32, 0.75) / wj:
                            for name, f in (("sin", np.sin), ("cos", np.cos)):
                                add(("*", ("exp", ("*", P, ("x", i))), (name, ("*", Q, ("x", j)))),
                                    (-float(a), float(b)), decay * f(b * X[:, j]))
        F = np.array(rows).reshape(-1, n)
        peak = np.abs(F).max(axis=1)
        keep = peak > 0
        F, index = F[keep] / peak[keep, None], np.flatnonzero(keep)
        cost = np.array([NODE_COST * size(nodes[i]) + len(thetas[i]) * np.log(n) for i in index])
        # Of terms that are proportional on the data, keep the shortest.
        order = np.argsort(cost, kind="stable")
        seen, chosen = set(), []
        sign = np.sign(F[np.arange(len(F)), np.abs(F).argmax(axis=1)])
        rounded = np.round(F * sign[:, None], 7)
        for i in order:
            key = rounded[i].tobytes()
            if key not in seen:
                seen.add(key)
                chosen.append(i)
        self.F, self.cost = F[chosen], cost[chosen]
        self.nodes = [nodes[index[i]] for i in chosen]
        self.thetas = [thetas[index[i]] for i in chosen]


def _transform(y: np.ndarray, link: str) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Linked target and the row weights that keep errors on the scale of y."""
    if link == "id":
        return y, np.ones(len(y))
    if link == "log" and np.all(y > 0):
        return np.log(y), y.copy()
    if link == "inv" and (np.all(y > 0) or np.all(y < 0)) and np.ptp(y) > 0:
        return 1 / y, y ** 2
    if link == "sq" and np.all(y > 0):
        return y ** 2, 1 / (2 * y)
    return None, y


def _beam(library: Library, y, link, relative, depth, width):
    target, weights = _transform(y, link)
    if target is None:
        return
    if relative:
        weights = weights / np.maximum(np.abs(y), 1e-3 * np.abs(y).max())
    n = len(y)
    b = target * weights
    F = np.vstack([library.F, np.ones(n)]) * weights       # last row: intercept
    norm = np.sqrt((F ** 2).sum(axis=1))
    F /= np.maximum(norm, 1e-300)[:, None]
    cost = np.append(library.cost, NODE_COST) + np.log(n)
    scale = (y * (1 / np.maximum(np.abs(y), 1e-300)) if relative else y)
    floor = (FLOOR * (1.0 if relative else max(np.std(scale), 1e-300))) ** 2

    def score(r, room, paid, exclude):
        c = F @ r
        gain = np.where(room > 1e-7, c ** 2 / np.maximum(room, 1e-7), 0)
        total = n * np.log(np.maximum(r @ r - gain, 0) / n + floor) + cost + paid
        total[list(exclude)] = np.inf
        return total

    def extend(basis, r, room, i):
        q = F[i].copy()
        for v in basis:
            q -= (v @ q) * v
        length = np.sqrt(q @ q)
        if length < 1e-6:
            return None
        q /= length
        return basis + [q], r - (q @ r) * q, room - (F @ q) ** 2

    results = {}
    states = [((), [], b, np.ones(len(F)), 0.0)]
    for level in range(depth):
        grown = []
        for chosen, basis, r, room, paid in states:
            total = score(r, room, paid, chosen)
            for i in np.argpartition(total, width)[:width]:
                grown.append((total[i], chosen + (int(i),), basis, r, room, paid + cost[i], i))
        grown.sort(key=lambda g: g[0])
        states, seen = [], set()
        for total, chosen, basis, r, room, paid, i in grown:
            key = tuple(sorted(chosen))
            if key in seen or not np.isfinite(total):
                continue
            seen.add(key)
            results[key] = float(total)
            if len(states) < width:
                bigger = extend(basis, r, room, i)
                if bigger:
                    states.append((chosen,) + bigger + (paid,))
        # Greedy growth can lock in a wrong early term: try replacing each one.
        for key in sorted(seen, key=results.get)[:3] if level else []:
            for _ in range(4):
                best = (results[key], key)
                for out in key:
                    rest = tuple(i for i in key if i != out)
                    state = ([], b, np.ones(len(F)))
                    for i in rest:
                        state = extend(*state, i) or state
                    total = score(state[1], state[2], cost[list(rest)].sum(), rest)
                    for i in np.argpartition(total, 3)[:3]:
                        new = tuple(sorted(rest + (int(i),)))
                        results.setdefault(new, float(total[i]))
                        if total[i] < best[0] - 1e-6:
                            best = (float(total[i]), new)
                if best[1] == key:
                    break
                key = best[1]
    for key, total in results.items():
        yield total, key, link, relative


def _shortlist(library: Library, found, best: int = 12, each: int = 5, single: int = 14):
    """The best overall plus the best of each size, one per structure, so simple
    formulas get polished before a coarse grid value counts against them."""
    last, picked, structures, sizes, overall = len(library.nodes), [], set(), {}, 0
    for _, chosen, _, _ in found:
        structure = frozenset(library.nodes[i] if i != last else "1" for i in chosen)
        if structure in structures:
            continue
        count = sizes.get(len(chosen), 0)
        if overall < best or count < (single if len(chosen) == 1 else each):
            structures.add(structure)
            sizes[len(chosen)] = count + 1
            overall += 1
            picked.append(chosen)
    return picked


def _start(library: Library, chosen, link, relative, X, y) -> Optional[Model]:
    last = len(library.nodes)
    picks = [i for i in chosen if i != last]
    model = Model([library.nodes[i] for i in picks], last in chosen, link, relative)
    theta = np.array([t for i in picks for t in library.thetas[i]])
    return model if solve_linear(model, theta, X, y) else None


def solve_linear(model: Model, theta, X, y) -> bool:
    target, weights = _transform(y, model.link)
    if target is None:
        return False
    if model.relative:
        weights = weights / np.maximum(np.abs(y), 1e-3 * np.abs(y).max())
    columns, at = [], 0
    with np.errstate(all="ignore"):
        for term, count in zip(model.terms, model.counts):
            columns.append(evaluate(term, X, theta[at:at + count]))
            at += count
        if model.intercept:
            columns.append(np.ones(len(X)))
        A = np.array(columns).T.reshape(len(X), -1) * weights[:, None]
    if not np.all(np.isfinite(A)):
        return False
    scale = np.maximum(np.abs(A).max(axis=0), 1e-300)
    coef = np.linalg.lstsq(A / scale, target * weights, rcond=1e-12)[0] / scale
    model.w = np.concatenate([coef, theta])
    return True


def fit(model: Model, X: np.ndarray, y: np.ndarray, iterations: int = 25) -> bool:
    """Levenberg-Marquardt on the scale of y, then noise, covariance and score."""
    with np.errstate(all="ignore"):          # overflow is caught by the finite checks
        try:
            return _fit(model, X, y, iterations)
        except np.linalg.LinAlgError:
            return False


def _fit(model: Model, X: np.ndarray, y: np.ndarray, iterations: int) -> bool:
    n, k = len(y), model.k
    if n <= k + 1:
        return False
    row = 1 / np.maximum(np.abs(y), 1e-3 * np.abs(y).max()) if model.relative else np.ones(n)

    def residual(w):
        return (y - model.predict(X, w)) * row

    w, r = model.w.copy(), residual(model.w)
    if not np.all(np.isfinite(r)):
        return False
    best, damping = r @ r, 1e-3
    if any(model.counts) or model.link != "id":
        for _ in range(iterations):
            J = model.jacobian(X, w) * row[:, None]
            if not np.all(np.isfinite(J)):
                break
            scale = np.maximum(np.sqrt((J ** 2).sum(axis=0)), 1e-300)
            Js = J / scale
            A, g = Js.T @ Js, Js.T @ r
            moved = False
            for _ in range(6):
                step = np.linalg.solve(A + damping * np.eye(k), g) / scale
                trial = residual(w + step)
                if np.all(np.isfinite(trial)) and trial @ trial < best:
                    gain = 1 - (trial @ trial) / max(best, 1e-300)
                    w, r, best, damping, moved = w + step, trial, trial @ trial, damping / 5, True
                    break
                damping *= 5
            if not moved or gain < 1e-9:
                break
    model.w = w
    mean = model.predict(X)
    J = model.jacobian(X) * row[:, None]
    if not np.all(np.isfinite(J)) or not np.all(np.isfinite(mean)):
        return False
    floor = FLOOR * (1.0 if model.relative else max(np.std(y), 1e-300))
    model.dof = n - k
    model.sigma = float(np.sqrt(best / model.dof + floor ** 2))
    scale = np.maximum(np.sqrt((J ** 2).sum(axis=0)), 1e-300)
    model.cov = np.linalg.pinv((J / scale).T @ (J / scale), rcond=1e-10) / scale[:, None] / scale * model.sigma ** 2
    ml = np.sqrt(best / n + floor ** 2)
    deviance = 2 * n * np.log(ml) + n * np.log(2 * np.pi) + best / ml ** 2
    if model.relative:
        deviance += 2 * np.log(1 / row).sum()
    model.score = float(deviance + (k + 1) * np.log(n) + model.complexity())
    return True


def fit_seed(node, X, y, relative=False, origin="seed", starts=24) -> Optional[Model]:
    """Fit a formula proposed from outside, trying many starting points."""
    rng = np.random.default_rng(0)
    best = None
    count = Model([node], False).counts[0]
    for _ in range(starts if count else 1):
        theta = np.exp(rng.normal(0, 2, count)) * rng.choice([1, 1, 1, -1], count)
        for intercept in (False, True):
            model = Model([node], intercept, "id", relative, origin)
            if solve_linear(model, theta, X, y) and fit(model, X, y) and (best is None or model.score < best.score):
                best = model
    return best


def _prune(model: Model, X, y) -> Model:
    """Drop terms that do not earn their place."""
    improved = True
    while improved and len(model.terms) + model.intercept > 1:
        improved = False
        for i in range(len(model.terms) + int(model.intercept)):
            drop_intercept = i == len(model.terms)
            terms = model.terms if drop_intercept else model.terms[:i] + model.terms[i + 1:]
            trial = Model(terms, model.intercept and not drop_intercept, model.link, model.relative, model.origin)
            at = len(model.terms) + int(model.intercept)
            theta = []
            for j, count in enumerate(model.counts):
                if drop_intercept or j != i:
                    theta.extend(model.w[at:at + count])
                at += count
            if solve_linear(trial, np.array(theta), X, y) and fit(trial, X, y) and trial.score < model.score:
                model, improved = trial, True
                break
    return model


def valid(model: Model, pool: np.ndarray) -> bool:
    """A law must give finite values across the whole domain."""
    values = model.predict(pool)
    return bool(np.all(np.isfinite(values)))


def same(a: Model, b: Model, pool: np.ndarray, tolerance: float = 0.01) -> bool:
    pa, pb = a.predict(pool), b.predict(pool)
    scale = max(np.std(pa), 1e-12 * (abs(pa).max() + 1e-300))
    return bool(np.sqrt(np.mean((pa - pb) ** 2)) <= tolerance * scale)


def search(X: np.ndarray, y: np.ndarray, limits: np.ndarray, pool: np.ndarray,
           seeds: Sequence = (), carried: Sequence[Model] = (), depth: int = 4, width: int = 8, keep: int = 10) -> List[Model]:
    """Ranked, functionally distinct hypotheses. Always includes 'no effect'."""
    constant = Model([], True)
    constant.w = np.array([y.mean()])
    fit(constant, X, y)
    if np.std(y) <= 1e-12 * max(np.abs(y).max(), 1e-300):
        return [constant]
    library = Library(X, limits)
    depth = min(depth, max(1, (len(y) - 4) // 3))
    runs = [("id", False), ("log", False), ("inv", False), ("sq", False)]
    if np.all(y > 0) or np.all(y < 0):
        runs += [("id", True), ("log", True), ("inv", True)]
    models = []
    for link, relative in runs:
        found = sorted(_beam(library, y, link, relative, depth, width), key=lambda f: f[0])
        for chosen in _shortlist(library, found):
            model = _start(library, chosen, link, relative, X, y)
            if model and fit(model, X, y):
                models.append(model)
    for old in carried:                       # yesterday's ideas compete again
        model = Model(old.terms, old.intercept, old.link, old.relative, old.origin)
        model.w = old.w.copy()
        if model.terms and solve_linear(model, old.w[len(old.w) - sum(old.counts):], X, y) and fit(model, X, y):
            models.append(model)
    for node, origin in seeds:
        for relative in (False, True):
            model = fit_seed(node, X, y, relative, origin)
            if model:
                models.append(model)
    models.sort(key=lambda m: m.score)
    models = [_prune(m, X, y) for m in models[:25]] + [constant]
    models.sort(key=lambda m: m.score)
    out: List[Model] = []
    for model in models:
        if not valid(model, pool):
            continue
        twin = next((o for o in out if same(o, model, pool)), None)
        if twin is None:
            if len(out) < keep:
                out.append(model)
        elif (model.terms and len(twin.twins) < 3 and model.score < twin.score + 12
              and all((model.terms, model.link) != (o.terms, o.link) for o in [twin] + twin.twins)):
            twin.twins.append(model)
    if constant not in out:
        out.append(constant)
    return out
