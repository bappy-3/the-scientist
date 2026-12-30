"""The discovery loop.

explore:  propose rival laws, measure where they disagree most, repeat
freeze:   commit the leading law and its predictions at new points
confirm:  measure those points; the law survives or is refuted
verdict:  law | underdetermined | no_effect | unknown

All state is in the ledger, so a stopped run continues from its last entry."""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from .expr import Model
from .ledger import Ledger
from .search import FLOOR, fit, same, search
from .surrogate import Surrogate
from .worlds import TableWorld, World

EVIDENCE = 20.0       # e-value at which a frozen rival is rejected (level 1/20)
TESTS = 12            # fresh measurements per confirmation


class DiscoveryError(Exception):
    pass


def log_density(y, mean, sd, dof) -> np.ndarray:
    """Student t predictive density: small samples get heavier tails."""
    c = math.lgamma((dof + 1) / 2) - math.lgamma(dof / 2) - 0.5 * math.log(dof * math.pi)
    return c - np.log(sd) - (dof + 1) / 2 * np.log1p(((y - mean) / sd) ** 2 / dof)


def f_quantile(m: int, dof: int, level: float) -> float:
    rng = np.random.default_rng(0)
    return float(np.quantile((rng.chisquare(m, 200000) / m) / (rng.chisquare(dof, 200000) / dof), level))


class Discovery:
    def __init__(self, world: World, ledger: Ledger, budget: int = 80, seed: int = 0,
                 seeds: Sequence = (), say: Callable[[str], None] = lambda s: None,
                 design: str = "active"):
        self.world, self.ledger, self.say, self.design = world, ledger, say, design
        self.seeds = list(seeds)
        opened = ledger.of("open")
        if opened:
            budget, seed, self.design = opened[0]["budget"], opened[0]["seed"], opened[0]["design"]
            if opened[0]["variables"] != world.names or not np.allclose(opened[0]["limits"], world.limits):
                raise DiscoveryError("This record belongs to a different experiment")
        minimum = self.first(len(world.names)) + 8 + TESTS
        if isinstance(world, TableWorld):
            budget = min(budget, len(world.X))
        if budget < minimum:
            raise DiscoveryError("The budget must allow at least {} measurements here".format(minimum))
        if not opened:
            ledger.add("open", variables=world.names, limits=world.limits.tolist(), output=world.output,
                       budget=budget, seed=seed, design=design)
        self.budget, self.seed = budget, seed
        if isinstance(world, TableWorld):
            for entry in ledger.of("observe"):
                world.mark(entry["x"])
        self.reference = world.X if isinstance(world, TableWorld) else world.pool(np.random.default_rng(7), 600)

    @staticmethod
    def first(d: int) -> int:
        return max(10, 4 * d + 4)

    # -- state, always read from the ledger
    def data(self, upto: Optional[int] = None):
        seen = [e for e in self.ledger.of("observe")[:upto] if e["y"] is not None]
        return (np.array([e["x"] for e in seen]).reshape(-1, len(self.world.names)),
                np.array([e["y"] for e in seen], float))

    def spent(self) -> int:
        return len(self.ledger.of("observe"))

    def _rng(self, salt: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, self.spent(), salt])

    def observe(self, x, purpose: str) -> Optional[float]:
        y = self.world.measure(np.asarray(x, float))
        self.ledger.add("observe", x=[float(v) for v in x], y=y, purpose=purpose)
        recent = self.ledger.of("observe")[-5:]
        if len(recent) == 5 and all(e["y"] is None for e in recent):
            raise DiscoveryError("Five measurements in a row failed. {}".format(getattr(self.world, "error", "")))
        return y

    # -- main loop
    def run(self) -> Dict[str, Any]:
        done = self.ledger.of("verdict")
        if done:
            return done[-1]
        start = self.first(len(self.world.names))
        points = self.world.initial(np.random.default_rng([self.seed, 1]), start)
        if self.world.repeats:                       # repeats expose the noise
            points = np.vstack([points[:-3], points[:3]])
        while self.spent() < start:
            self.observe(points[self.spent()], "explore")
        while True:
            frozen = self._pending()
            if frozen:
                self._confirm(frozen)
                continue
            outcome = self._last_test()
            left = self.budget - self.spent()
            if outcome and outcome["passed"] and (not outcome["unresolved"] or left < TESTS + 4):
                return self._finish("law" if not outcome["unresolved"] else "underdetermined", outcome)
            if outcome and outcome["null_holds"] and self.spent() >= max(40, self.budget // 2):
                return self._finish("no_effect", outcome)
            if left < TESTS:
                return self._finish("unknown", None)
            X, y = self.data()
            if len(y) < 8:
                raise DiscoveryError("Too few successful measurements to continue")
            carried = [Model.load(m) for m in (self.ledger.of("think") or [{"models": []}])[-1]["models"]]
            models = search(X, y, self.world.limits, self.reference, self.seeds, carried)
            surrogate = Surrogate(self.world.limits, self.world.log_axes).fit(X, y)
            stable = self._think(models)
            if stable or left < TESTS + 4:
                self._freeze(models, surrogate)
            else:
                points = self._design(models, surrogate, min(4, left - TESTS))
                if self.world.repeats and len(points) == 4:
                    points[3] = X[self._rng(4).integers(len(X))]
                for x in points:
                    self.observe(x, "explore")

    def _think(self, models: List[Model]) -> bool:
        """Record the current ranking. Stable: the same law led last time too,
        with fresh data in between."""
        lead = models[0]
        earlier = self.ledger.of("think")
        repeat = bool(earlier) and earlier[-1]["at"] < self.spent() and same(
            Model.load(earlier[-1]["lead"]), lead, self.reference, 0.05 if lead.terms else 0.5)
        if not lead.terms:
            repeat = bool(earlier) and not earlier[-1]["lead"]["terms"]
        names = self.world.names
        self.ledger.add("think", at=self.spent(), lead=lead.dump(), models=[m.dump() for m in models[:6]],
                        ranking=[[m.describe(names), round(m.score, 2)] for m in models[:5]])
        self.say("[{:>3}/{}] leading: {} = {}   ({} rivals)".format(
            self.spent(), self.budget, self.world.output, lead.describe(names), len(models) - 1))
        return repeat and self.spent() >= self.first(len(names)) + 4

    # -- choosing measurements
    def _spread_out(self, pool, value, count, scale) -> List[np.ndarray]:
        """Highest values first, but not all in one spot."""
        chosen, value = [], np.nan_to_num(value, nan=0.0, posinf=1e300).copy()
        U = scale(pool)
        for _ in range(min(count, len(pool))):
            i = int(np.argmax(value))
            chosen.append(pool[i])
            gap = np.sqrt(((U - U[i]) ** 2).mean(axis=1))
            value = value * np.clip(gap / 0.2, 0, 1)
            value[i] = -1
        return chosen

    def _design(self, models: List[Model], surrogate: Surrogate, count: int) -> List[np.ndarray]:
        rng = self._rng(2)
        pool = self.world.pool(rng, 1500)
        if self.design == "random":
            return list(pool[:count])
        rivals = models[:6]
        weights = np.exp(-0.5 * np.clip([m.score - rivals[0].score for m in rivals], 0, 60) / 4)
        weights = np.append(weights / weights.sum() * 0.8, 0.2)
        means, sds = zip(*[m.predictive(pool) for m in rivals + [surrogate]])
        means, sds = np.array(means), np.maximum(np.array(sds), 1e-300)
        noise = np.average(sds[:-1] ** 2, axis=0, weights=weights[:-1])
        centre = np.average(means, axis=0, weights=weights)
        disagreement = np.average((means - centre) ** 2, axis=0, weights=weights) / noise
        return self._spread_out(pool, np.log1p(disagreement), count, surrogate.unit)

    # -- commit, then test
    def _freeze(self, models: List[Model], surrogate: Surrogate) -> None:
        law = models[0]
        rivals = [m for m in models[1:] if m.terms][:3]
        constant = next((m for m in models if not m.terms), None)
        rng = self._rng(3)
        pool = self.world.pool(rng, 2000)
        others = rivals + [surrogate] + ([constant] if constant is not None and law.terms else [])
        mean, sd = law.predictive(pool)
        value = np.zeros(len(pool))
        for other in others:
            m, s = other.predictive(pool)
            gap = (m - mean) ** 2 / np.maximum(s ** 2 + sd ** 2, 1e-300)
            value += np.log1p(gap) / max(np.log1p(gap).max(), 1e-300)
        points = self._spread_out(pool[4:], value[4:], TESTS - 4, surrogate.unit) + list(pool[:4])
        P = np.array(points)

        def stated(name, model):
            m, s = model.predictive(P)
            return {"name": name, "mean": m.tolist(), "sd": np.maximum(s, 1e-300).tolist(), "dof": int(model.dof)}

        names = self.world.names
        self.ledger.add("freeze", at=self.spent(), law=law.dump(), formula=law.describe(names),
                        points=P.tolist(), prediction=stated("law", law),
                        rivals=[stated(m.describe(names), m) for m in rivals],
                        rival_models=[m.dump() for m in rivals],
                        twins=[m.describe(names) for m in law.twins],
                        surrogate=stated("no formula (Gaussian process)", surrogate),
                        constant=stated("no effect", constant) if constant is not None and law.terms else None)
        self.say("Committed {} predictions for: {} = {}".format(TESTS, self.world.output, law.describe(names)))

    def _pending(self) -> Optional[Dict[str, Any]]:
        frozen, tested = self.ledger.of("freeze"), self.ledger.of("test")
        return frozen[-1] if len(frozen) > len(tested) else None

    def _last_test(self) -> Optional[Dict[str, Any]]:
        tested = self.ledger.of("test")
        return tested[-1] if tested and tested[-1]["at"] == self.spent() else None

    def _confirm(self, frozen: Dict[str, Any]) -> None:
        done = self.spent() - frozen["at"]
        for x in frozen["points"][done:]:
            self.observe(x, "confirm")
        ys = [e["y"] for e in self.ledger.of("observe")[frozen["at"]:frozen["at"] + TESTS]]
        ok = np.array([v is not None for v in ys])
        y = np.array([v if v is not None else 0.0 for v in ys])[ok]
        result: Dict[str, Any] = {"at": self.spent(), "formula": frozen["formula"], "measured": int(ok.sum())}
        reasons = []
        if ok.sum() < 6:
            reasons.append("too few of the test measurements succeeded")
            result.update(passed=False, reasons=reasons, unresolved=[], evidence={}, null_holds=False)
            self.ledger.add("test", **result)
            return

        def density(p):
            return float(log_density(y, np.array(p["mean"])[ok], np.array(p["sd"])[ok], p["dof"]).sum())

        law = frozen["prediction"]
        z = (y - np.array(law["mean"])[ok]) / np.array(law["sd"])[ok]
        misfit, limit = float(np.mean(z ** 2)), f_quantile(int(ok.sum()), law["dof"], 0.999)
        null_holds = False
        own = density(law)

        def evidence(p):
            return float(np.exp(np.clip(own - density(p), -300, 300)))

        table = {p["name"]: evidence(p) for p in frozen["rivals"]}
        free = evidence(frozen["surrogate"])
        if misfit > limit:
            reasons.append("predictions missed: mean squared error {:.3g} noise units, limit {:.3g}".format(misfit, limit))
        if free < 1 / EVIDENCE:
            reasons.append("a formula-free model predicted better by a factor of {:.3g}".format(1 / free))
        if frozen["constant"]:
            table["no effect"] = evidence(frozen["constant"])
            if table["no effect"] < EVIDENCE:
                reasons.append("it does not clearly beat 'no effect'")
                null_holds = self._null_holds(frozen, y, ok)
        excess = self._lack_of_fit(frozen["law"])
        if excess:
            reasons.append(excess)
        if not frozen["law"]["terms"]:
            # Nothing can exclude an arbitrarily small effect; ask for more data instead.
            unresolved = [] if self.spent() >= max(40, self.budget // 2) else ["an effect too small to see yet"]
        else:
            beaten = self._outscored(frozen)
            unresolved = [p["name"] for p, lost in zip(frozen["rivals"], beaten)
                          if table[p["name"]] < EVIDENCE and not lost]
        result.update(passed=not reasons, reasons=reasons, misfit=misfit, limit=limit,
                      evidence=table, against_free=free, unresolved=unresolved,
                      null_holds=null_holds)
        self.ledger.add("test", **result)
        self.say("   {}{}".format("SURVIVED" if not reasons else "REFUTED: " + "; ".join(reasons),
                                  "  ({} rival(s) still open)".format(len(unresolved)) if unresolved and not reasons else ""))

    def _lack_of_fit(self, dumped: Dict[str, Any]) -> str:
        """Repeated measurements show the true noise. A law that leaves much
        more scatter than that is missing something."""
        X, y = self.data()
        law, groups = Model.load(dumped), {}
        for x, value in zip(X, y):
            groups.setdefault(tuple(x), []).append(value)
        unit = law.spread(law.predict(X)) / law.sigma
        units = {tuple(x): u for x, u in zip(X, unit)}
        squares = sum(np.var(v) * len(v) / units[k] ** 2 for k, v in groups.items() if len(v) > 1)
        dof = sum(len(v) - 1 for v in groups.values())
        if dof < 3:
            return ""
        floor = FLOOR * (1.0 if law.relative else np.std(y))
        pure = max(squares / dof, floor ** 2)
        left = float(np.mean(((y - law.predict(X)) / unit) ** 2))
        if left / pure > f_quantile(len(y), dof, 0.999):
            return "leftover scatter is {:.3g} times the noise seen in repeats".format(math.sqrt(left / pure))
        return ""

    def _null_holds(self, frozen: Dict[str, Any], y: np.ndarray, ok: np.ndarray) -> bool:
        """Does 'no effect' itself survive the test its rival failed?"""
        flat, free = frozen["constant"], frozen["surrogate"]
        own = log_density(y, np.array(flat["mean"])[ok], np.array(flat["sd"])[ok], flat["dof"]).sum()
        other = log_density(y, np.array(free["mean"])[ok], np.array(free["sd"])[ok], free["dof"]).sum()
        z = (y - np.array(flat["mean"])[ok]) / np.array(flat["sd"])[ok]
        X, all_y = self.data()
        constant = Model([], True)
        constant.w = np.array([all_y.mean()])
        return bool(np.mean(z ** 2) <= f_quantile(int(ok.sum()), flat["dof"], 0.999)
                    and own - other > -math.log(EVIDENCE)
                    and fit(constant, X, all_y) and not self._lack_of_fit(constant.dump()))

    def _outscored(self, frozen: Dict[str, Any]) -> List[bool]:
        """Rivals that are far worse once refitted to everything measured."""
        X, y = self.data()
        law = Model.load(frozen["law"])
        base = law.score if fit(law, X, y) else np.inf
        out = []
        for dumped in frozen["rival_models"]:
            rival = Model.load(dumped)
            out.append(bool(fit(rival, X, y) and rival.score - base > 2 * math.log(EVIDENCE ** 2)))
        return out

    # -- verdict
    def _finish(self, verdict: str, outcome: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        X, y = self.data()
        surrogate = Surrogate(self.world.limits, self.world.log_axes).fit(X, y)
        importance = np.clip(surrogate.importance(self.reference), 0, None)
        refuted = [t["formula"] for t in self.ledger.of("test") if not t["passed"]]
        out: Dict[str, Any] = {"verdict": verdict, "measurements": self.spent(), "refuted": refuted,
                               "influence": dict(zip(self.world.names, np.round(importance, 4).tolist()))}
        if outcome:
            frozen = self.ledger.of("freeze")[-1]
            law = Model.load(frozen["law"])
            tested = law.describe(self.world.names)
            if not fit(law, X, y):                    # constants from all the data
                law = Model.load(frozen["law"])
            if not law.terms or verdict == "no_effect":
                law = Model([], True)
                law.w = np.array([y.mean()])
                fit(law, X, y)
                out["verdict"] = verdict = "no_effect"
            sd = np.sqrt(np.maximum(np.diag(law.cov), 0))
            out.update(formula=law.describe(self.world.names), tested_formula=tested, law=law.dump(),
                       constants=[[float(v), float(1.96 * s)] for v, s in zip(law.w, sd)],
                       noise=float(law.sigma), relative_noise=law.relative,
                       unused=[n for i, n in enumerate(self.world.names) if i not in law.used()],
                       same_curve=frozen["twins"], evidence=outcome["evidence"], unresolved=outcome["unresolved"], misfit=outcome["misfit"])
        self.ledger.add("verdict", **out)
        return out
