"""Expressions and models.

An expression is a nested tuple: ('x', i) variable, ('p', k) parameter,
('n', value) number, (op, a) or (op, a, b). A Model is
    y = link^-1( c0 + c1*term1 + c2*term2 + ... )
where terms may hold their own nonlinear parameters.
"""
from __future__ import annotations

import ast
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

UNARY = {"sin": np.sin, "cos": np.cos, "exp": np.exp, "log": np.log, "sqrt": np.sqrt, "tanh": np.tanh}
BINARY = {"+": np.add, "-": np.subtract, "*": np.multiply, "/": np.divide, "^": np.power}
LINKS = ("id", "inv", "log", "sq")
NODE_COST = 4.0   # description length per symbol, on the -2 log likelihood scale


def evaluate(node, X: np.ndarray, theta: Sequence[float]) -> np.ndarray:
    kind = node[0]
    if kind == "x":
        return X[:, node[1]]
    if kind == "p":
        return np.full(len(X), theta[node[1]])
    if kind == "n":
        return np.full(len(X), float(node[1]))
    if len(node) == 2:
        return UNARY[kind](evaluate(node[1], X, theta))
    return BINARY[kind](evaluate(node[1], X, theta), evaluate(node[2], X, theta))


def size(node) -> int:
    if node[0] in ("x", "p", "n"):
        return 1
    return 1 + sum(size(c) for c in node[1:])


def variables(node) -> set:
    if node[0] == "x":
        return {node[1]}
    if node[0] in ("p", "n"):
        return set()
    return set().union(*(variables(c) for c in node[1:]))


def params(node) -> int:
    """Number of parameters (they are numbered 0..k-1)."""
    if node[0] == "p":
        return node[1] + 1
    if node[0] in ("x", "n"):
        return 0
    return max(params(c) for c in node[1:])


def _num(value: float, digits: int = 5) -> str:
    return "{:.{}g}".format(value, digits)


RANK = {"+": 1, "-": 1, "*": 2, "/": 2, "^": 4}


def text(node, names: Sequence[str], theta: Sequence[float], digits: int = 5) -> str:
    def go(n, parent=0, right=False):
        kind = n[0]
        if kind == "x":
            return names[n[1]]
        if kind in ("p", "n"):
            s = _num(theta[n[1]] if kind == "p" else n[1], digits)
            return "({})".format(s) if s.startswith("-") and parent else s
        if len(n) == 2:
            return "{}({})".format(kind, go(n[1]))
        rank = RANK[kind]
        s = "{}{}{}".format(go(n[1], rank + (kind == "^")), " {} ".format(kind) if rank == 1 else kind, go(n[2], rank, True))
        return "({})".format(s) if rank < parent or (right and rank == parent) else s
    return go(node)


def to_json(node):
    return [node[0]] + [to_json(c) if isinstance(c, tuple) else c for c in node[1:]]


def from_json(data):
    return tuple([data[0]] + [from_json(c) if isinstance(c, list) else c for c in data[1:]])


def parse(source: str, names: Sequence[str]):
    """Formula text to an expression. Unknown names become parameters. The text
    is walked as a syntax tree and never executed."""
    if len(source) > 500:
        raise ValueError("formula too long")
    found: Dict[str, int] = {}
    ops = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "^"}

    def go(n):
        if isinstance(n, ast.Expression):
            return go(n.body)
        if isinstance(n, ast.BinOp) and type(n.op) in ops:
            return (ops[type(n.op)], go(n.left), go(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return ("*", ("n", -1.0), go(n.operand))
        if isinstance(n, ast.Name):
            if n.id in names:
                return ("x", list(names).index(n.id))
            return ("p", found.setdefault(n.id, len(found)))
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return ("n", float(n.value))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in UNARY and len(n.args) == 1:
            return (n.func.id, go(n.args[0]))
        raise ValueError("unsupported syntax in formula")

    try:
        node = go(ast.parse(source.replace("^", "**").strip(), mode="eval"))
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("cannot parse formula: {}".format(exc))
    if len(found) > 6 or size(node) > 40:
        raise ValueError("formula too complex")
    return node


class Model:
    """Parameters are ordered: one coefficient per term, intercept, then the
    nonlinear parameters of each term."""

    def __init__(self, terms: List[Tuple], intercept: bool, link: str = "id",
                 relative: bool = False, origin: str = "search"):
        self.terms, self.intercept, self.link = list(terms), intercept, link
        self.relative, self.origin = relative, origin
        self.counts = [params(t) for t in self.terms]
        self.w = np.zeros(self.k)          # fitted parameters
        self.cov = np.zeros((self.k, self.k))
        self.sigma, self.dof, self.score = 1.0, 1, np.inf
        self.twins: List["Model"] = []     # other formulas that trace the same curve

    @property
    def k(self) -> int:
        return len(self.terms) + int(self.intercept) + sum(self.counts)

    def predict(self, X: np.ndarray, w: np.ndarray = None) -> np.ndarray:
        w = self.w if w is None else w
        with np.errstate(all="ignore"):
            out = np.full(len(X), w[len(self.terms)] if self.intercept else 0.0)
            at = len(self.terms) + int(self.intercept)
            for i, term in enumerate(self.terms):
                out = out + w[i] * evaluate(term, X, w[at:at + self.counts[i]])
                at += self.counts[i]
            if self.link == "inv":
                return 1.0 / out
            if self.link == "log":
                return np.exp(out)
            if self.link == "sq":
                return np.sqrt(out)
            return out

    def jacobian(self, X: np.ndarray, w: np.ndarray = None) -> np.ndarray:
        w = self.w if w is None else w
        J = np.empty((len(X), len(w)))
        for i in range(len(w)):
            h = 1e-6 * max(abs(w[i]), 1e-6)
            up, down = w.copy(), w.copy()
            up[i] += h
            down[i] -= h
            J[:, i] = (self.predict(X, up) - self.predict(X, down)) / (2 * h)
        return J

    def spread(self, mean: np.ndarray) -> np.ndarray:
        """Measurement noise at each point."""
        return self.sigma * np.maximum(np.abs(mean), 1e-9) if self.relative else np.full(len(mean), self.sigma)

    def predictive(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Mean and standard deviation of a new measurement."""
        mean = self.predict(X)
        with np.errstate(all="ignore"):
            J = self.jacobian(X)
            extra = np.einsum("ij,jk,ik->i", J, self.cov, J)
        return mean, np.sqrt(self.spread(mean) ** 2 + np.maximum(np.nan_to_num(extra, nan=0.0, posinf=1e300), 0))

    def complexity(self) -> float:
        return NODE_COST * (sum(size(t) for t in self.terms) + int(self.intercept) + (self.link != "id"))

    def used(self) -> set:
        return set().union(set(), *(variables(t) for t in self.terms))

    def describe(self, names: Sequence[str], digits: int = 5) -> str:
        at = len(self.terms) + int(self.intercept)
        parts = []
        for i, term in enumerate(self.terms):
            body = text(term, names, self.w[at:at + self.counts[i]], digits)
            at += self.counts[i]
            if term[0] in ("+", "-"):
                body = "({})".format(body)
            c = self.w[i]
            parts.append(("- " if c < 0 else "+ ") + _num(abs(c), digits) + "*" + body)
        if self.intercept or not parts:
            c = self.w[len(self.terms)] if self.intercept else 0.0
            parts.append(("- " if c < 0 else "+ ") + _num(abs(c), digits))
        out = " ".join(parts)
        out = out[2:] if out.startswith("+ ") else "-" + out[2:]
        return {"id": "{}", "inv": "1/({})", "log": "exp({})", "sq": "sqrt({})"}[self.link].format(out)

    def dump(self) -> Dict[str, Any]:
        return {"terms": [to_json(t) for t in self.terms], "intercept": self.intercept, "link": self.link,
                "relative": self.relative, "origin": self.origin, "w": list(map(float, self.w)),
                "cov": self.cov.tolist(), "sigma": float(self.sigma), "dof": int(self.dof),
                "score": float(self.score)}

    @classmethod
    def load(cls, data: Dict[str, Any]) -> "Model":
        m = cls([from_json(t) for t in data["terms"]], data["intercept"], data["link"],
                data["relative"], data["origin"])
        m.w, m.cov = np.array(data["w"]), np.array(data["cov"]).reshape(m.k, m.k)
        m.sigma, m.dof, m.score = data["sigma"], data["dof"], data["score"]
        return m
