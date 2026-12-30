"""Run with: python -m unittest discover -s tests"""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scientist.cli import verify
from scientist.discovery import run as discovery
from scientist.discovery.expr import Model, evaluate, parse
from scientist.discovery.kernel import Discovery, DiscoveryError
from scientist.discovery.ledger import Ledger, LedgerError
from scientist.discovery.search import fit, solve_linear
from scientist.discovery.worlds import BenchWorld, FunctionWorld, TableWorld, WorldError, read_spec
from scientist.project import Project
from scientist.tools import ToolError, reproduce

SPRING = '''VARIABLES = {"k": (1, 10), "x": (0.1, 2)}
OUTPUT = "force"
def experiment(k, x):
    print("chatter must not break the protocol")
    return k * x
'''


def spring(seed=0):
    return FunctionWorld(["k", "x"], [(1, 10), (.1, 2)], lambda k, x: k * x, .05, seed=seed)


class Stop(Exception):
    pass


class Formulas(unittest.TestCase):
    def test_parse_is_safe_and_fits(self):
        node = parse("A*x/(K + x)", ["x"])
        X = np.array([[1.0], [3.0]])
        np.testing.assert_allclose(evaluate(node, X, [2.0, 1.0]), [1.0, 1.5])
        for bad in ("__import__('os')", "x.real", "x[0]", "open(x)", "x if x else 1", "lambda: 1", "'a'"):
            with self.assertRaises(ValueError):
                parse(bad, ["x"])

    def test_exported_code_matches_the_model(self):
        """Every kind of term the search can produce, in every link."""
        from scientist.discovery.search import Library
        world = FunctionWorld(["a", "b"], [(1, 3), (1, 3)], lambda a, b: 0)
        X = world.pool(np.random.default_rng(0), 12)
        library, shapes = Library(X, world.limits), {}
        for node, theta in zip(library.nodes, library.thetas):
            shapes.setdefault(node, theta)
        for number, (node, theta) in enumerate(shapes.items()):
            m = Model([node], True, ("id", "inv", "log", "sq")[number % 4])
            m.w = np.array([-.01 if number % 3 else .02, 1.5] + list(theta))
            expected = m.predict(X[:3])
            if not np.all(np.isfinite(expected)):
                continue
            scope = {}
            exec(discovery.law_code(world, {"law": m.dump()}), scope)
            np.testing.assert_allclose([scope["law"](*x) for x in X[:3]], expected, rtol=1e-6, err_msg=str(node))

    def test_constants_and_intervals_are_right(self):
        rng, hits = np.random.default_rng(0), 0
        for _ in range(200):
            X = rng.uniform(0, 5, (30, 1))
            y = 3 * X[:, 0] + 1 + rng.normal(0, .5, 30)
            m = Model([("x", 0)], True)
            self.assertTrue(solve_linear(m, np.array([]), X, y) and fit(m, X, y))
            hits += abs(m.w[0] - 3) < 1.96 * m.cov[0, 0] ** .5
        self.assertGreater(hits, 178)      # nominal 190 of 200
        copy = Model.load(json.loads(json.dumps(m.dump())))
        np.testing.assert_allclose(copy.predict(X), m.predict(X))


class Kernel(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, str(self.tmp), True)

    def test_finds_law_and_ignores_nothing(self):
        result = Discovery(spring(), Ledger(), 60).run()
        self.assertEqual(result["verdict"], "law")
        self.assertAlmostEqual(result["constants"][0][0], 1, delta=.05)

    def test_noise_gives_no_law(self):
        for seed in range(3):
            world = FunctionWorld(["a", "b"], [(0, 1), (0, 5)], lambda a, b: 0.0, 1.0, seed=seed)
            self.assertNotEqual(Discovery(world, Ledger(), 60, seed).run()["verdict"], "law")

    def test_stopped_run_continues_to_the_same_answer(self):
        path = self.tmp / "ledger.jsonl"
        whole = Discovery(spring(), Ledger(), 60).run()
        for stop_at in (7, 19, 27):         # initial design, exploring, mid-confirmation
            path.write_text("")
            world, count = spring(), [0]
            measure = world.measure

            def limited(x):
                count[0] += 1
                if count[0] > stop_at:
                    raise Stop()
                return measure(x)

            world.measure = limited
            with self.assertRaises(Stop):
                Discovery(world, Ledger(path), 60).run()
            world.measure = measure        # same noise stream, new process state
            result = Discovery(world, Ledger(path), 60).run()
            self.assertEqual((result["verdict"], result["formula"]), (whole["verdict"], whole["formula"]))

    def test_ledger_detects_tampering_and_survives_a_crash(self):
        path = self.tmp / "ledger.jsonl"
        Discovery(spring(), Ledger(path), 60).run()
        lines = path.read_text().splitlines()
        self.assertEqual(Ledger(path).head, json.loads(lines[-1])["hash"])
        changed = json.loads(lines[5])
        changed["data"]["y"] = 123.0
        path.write_text("\n".join(lines[:5] + [json.dumps(changed)] + lines[6:]) + "\n")
        with self.assertRaises(LedgerError):
            Ledger(path)
        path.write_text("\n".join(lines[:9]) + "\n" + lines[9][:20])
        self.assertEqual(len(Ledger(path).entries), 9)
        self.assertEqual(len(path.read_text().splitlines()), 9)

    def test_confirmation_must_be_predicted(self):
        ledger = Ledger(self.tmp / "l.jsonl")
        ledger.add("observe", x=[1.0], y=1.0, purpose="confirm")
        with self.assertRaises(LedgerError):
            Ledger(self.tmp / "l.jsonl")

    def test_bench_asks_the_person(self):
        said, answers = [], iter(["oops", "2.5", "fail"])
        world = BenchWorld({"m": (0, 1)}, "y", lambda q: next(answers), said.append)
        self.assertEqual(world.measure([.5]), 2.5)
        self.assertIsNone(world.measure([.6]))
        self.assertTrue(all(v == float("{:.3g}".format(v)) for v in world.pool(np.random.default_rng(0), 50)[:, 0]))
        self.assertTrue(any("m = 0.5" in s for s in said))

    def test_table_rows_are_used_once(self):
        path = self.tmp / "t.csv"
        rng = np.random.default_rng(0)
        rows = ["a,b,y"] + ["{0},{1},{2}".format(a, b, 2 * a * b) for a, b in rng.uniform(1, 5, (90, 2))]
        path.write_text("\n".join(rows + ["1,,3"]))
        world = TableWorld(path, "y")
        result = Discovery(world, Ledger(), 80).run()
        self.assertEqual((result["verdict"], world.dropped), ("law", 1))
        self.assertEqual(len(world.taken), result["measurements"])
        with self.assertRaises(WorldError):
            TableWorld(path, "missing")

    def test_bad_inputs(self):
        with self.assertRaises(DiscoveryError):
            Discovery(spring(), Ledger(), 10)
        for spec in ('VARIABLES = {"exp": (0, 1)}', 'VARIABLES = {"a": (2, 1)}'):
            path = self.tmp / "e.py"
            path.write_text(spec)
            variables, output, _ = read_spec(path)
            with self.assertRaises(WorldError):
                BenchWorld(variables, output)
        path.write_text("VARIABLES = dict(a=1)")
        with self.assertRaises(WorldError):
            read_spec(path)


class InProject(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, str(self.tmp), True)
        self.project = Project.init(self.tmp / "p")
        self.addCleanup(self.project.store.close)
        self.file = self.project.root / "spring.py"
        self.file.write_text(SPRING)

    def test_sandboxed_discovery_verify_replicate(self):
        cfg = self.project.config()
        with self.assertRaises(ToolError):
            discovery.start(self.project, cfg, self.file, lambda a, c: False)
        text = discovery.start(self.project, cfg, self.file, lambda a, c: True, budget=60)
        self.assertIn("LAW FOUND", text)
        folder = next((self.project.root / "experiments").glob("E001*"))
        scope = {}
        exec((folder / "law.py").read_text(), scope)
        self.assertAlmostEqual(scope["law"](3, 1.5), 4.5, places=2)
        self.assertIn("Intact", verify(self.project, 1))
        self.assertIn("REPLICATED", reproduce(self.project, cfg, 1))
        claims = self.project.store.rows("SELECT status FROM claims ORDER BY id")
        self.assertEqual([c["status"] for c in claims], ["reproduced", "supported"])

    def test_language_model_only_proposes(self):
        class Fake:
            def complete(self, system, messages):
                return "Here you go:\n1. force = A*k*x^2\n- `A*k + B`\nimport os\n"
        ideas = discovery.consult(Fake(), "", ["k", "x"], "force", [(1, 10), (.1, 2)])
        self.assertEqual([f for f, _ in ideas], ["A*k*x^2", "A*k + B"])


if __name__ == "__main__":
    unittest.main()
