"""Run with: python -m unittest discover -s tests"""
import json
import random
import shutil
import tempfile
import unittest
from inspect import signature
from pathlib import Path
from unittest import mock

import numpy as np

from scientist.discovery.expr import Model
from scientist.discovery.ledger import Ledger
from scientist.project import Project
from scientist.research import autopilot, backtest, blocks, decide, effects, experimenter, gaps
from scientist.research.reading import Field, acronyms

GOOD = '''```python
# QUESTION: How does travel time depend on speed and distance?
# MECHANISM: Uniform motion, advanced in small time steps.
VARIABLES = {"speed": (1.0, 5.0), "distance": (1.0, 4.0)}
OUTPUT = "duration"
CONTROLS = [({"speed": 5.0, "distance": 1.0}, 0.19, 0.21), ({"speed": 1.0, "distance": 4.0}, 3.9, 4.1)]

def experiment(speed, distance):
    t, x, dt = 0.0, 0.0, 0.002
    while x < distance:
        x += speed * dt
        t += dt
    return t - (x - distance) / speed
```'''
FORMULA = GOOD.replace("    while x < distance:\n        x += speed * dt\n        t += dt\n", "").replace(
    "t - (x - distance) / speed", "distance / speed")
FLAT = GOOD.replace("return t - (x - distance) / speed", "return 1.0")
UNSAFE = GOOD.replace("VARIABLES", "import os\nVARIABLES", 1)


def corpus():
    """Two communities that share 'heat shock' but never meet; one open problem."""
    rng, papers = random.Random(0), []
    left = ["membrane tension", "ion channel", "osmotic stress", "lipid raft", "cell wall", "heat shock"]
    right = ["gene silencing", "protein folding", "histone mark", "codon bias", "ribosome stalling", "heat shock"]
    for i in range(120):
        words = rng.sample(left if i % 2 else right, 2)
        papers.append({"title": "Observations number {}".format(i), "year": 2015 + i % 10, "cited_by": i,
                       "authors": ["A. Author"], "doi": "10.1/{}".format(i), "url": "u",
                       "abstract": "We measured {} with {}. Yeast biology is the setting here.".format(*words)})
    papers[7]["abstract"] += " The influence of ion channel on membrane tension remains unclear."
    papers[9]["abstract"] += " How heat shock alters ion channel is poorly understood. Here we study it."
    return papers


class Scripted:
    def __init__(self, *replies, plans=()):
        self.replies, self.plans, self.asked = list(replies), list(plans), []
        self.fit = '{"parts": [{"part": "growth", "where": "growth"}, {"part": "speed", "where": "measured"}]}'

    def complete(self, system, messages):
        self.asked.append(messages[-1]["content"])
        if system == decide.JUDGE:
            return json.dumps([[n, 5, 5] for n in range(1, 9)])
        if system == experimenter.REVIEW:
            return '{"flaw": "", "fatal": false}'
        if system == experimenter.FIT:
            return self.fit
        if system == experimenter.menu():
            return self.plans.pop(0) if self.plans else '{"simulator": "none", "why": "no motion"}'
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply


class Reading(unittest.TestCase):
    def test_concepts_links_and_open_problems(self):
        field = Field("yeast biology", corpus())
        self.assertGreater(field.pair("ion channel", "membrane tension"), 0)
        self.assertEqual(field.pair("ion channel", "gene silencing"), 0)
        table = gaps.candidates(field)
        self.assertIn(("gene silencing", "ion channel"), [tuple(sorted(p)) for p in table["pairs"]])
        self.assertIn("heat shock", gaps.bridges(field, "ion channel", "gene silencing"))
        found = gaps.stated(field, 2025)
        self.assertIn("remains unclear", found[0]["text"])           # the other one closes its own gap
        self.assertEqual([g["closed"] for g in found[:1]], [False])

    def test_acronyms_are_learned(self):
        text = "Convolutional neural networks (CNNs) work."
        self.assertEqual(acronyms([text, text]), {"cnn": "convolutional neural network"})

    def test_scores(self):
        y = np.array([0, 0, 1, 1])
        self.assertEqual(backtest.auc(np.array([1, 2, 3, 4.0]), y), 1.0)
        self.assertEqual(backtest.auc(np.zeros(4), y), 0.5)
        self.assertEqual(backtest.precision(np.array([4, 1, 3, 2.0]), y, 2), 0.5)


class Deciding(unittest.TestCase):
    def test_choice_is_the_best_product_and_reports_doubt(self):
        def option(label, **values):
            return dict({f: 0.5 for f in decide.FACTORS}, label=label, **values)
        clear = decide.choose([option("a"), option("b", promise=0.9, meaning=0.9)])
        self.assertEqual((clear["choice"], clear["robust"]), (1, 1.0))
        close = decide.choose([option("a", promise=0.9), option("b", openness=0.89)])
        self.assertEqual(close["choice"], 0)
        self.assertLess(close["robust"], 0.8)

    def test_results_lead_to_the_right_step(self):
        step = lambda *a: decide.next_step(*a)["action"]
        self.assertEqual(step("law", None), "replicate")
        for case in (("law", True), ("law", False), ("unknown", None), ("no_effect", None), ("underdetermined", None)):
            self.assertEqual(step(*case), "test_effects")
        self.assertIn("dropped", decide.next_step("law", False)["reason"])


class Gates(unittest.TestCase):
    def test_static_checks(self):
        self.assertIn("travel time", experimenter.inspect(experimenter.extract(GOOD))["question"])
        for bad in (FORMULA, UNSAFE, "```\nx = 1\n```", GOOD.replace("# QUESTION", "# Q"), GOOD.replace("while x", "while (x")):
            with self.assertRaises(experimenter.Rejected):
                experimenter.inspect(experimenter.extract(bad))


class Controls(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, str(self.tmp), True)
        self.cfg = {"code_memory_mb": 2048}

    def refuse(self, code, why):
        with self.assertRaises(experimenter.Rejected) as caught:
            experimenter.trial(self.tmp, self.tmp / "draft", code, self.cfg)
        self.assertIn(why, str(caught.exception))

    def test_the_simulation_that_once_produced_a_false_paper_is_refused(self):
        code = (Path(__file__).parent / "data" / "broken_epidemic.py.txt").read_text()
        self.refuse(code, "CONTROLS is missing")
        low = {"initial_susceptible": 100, "infection_rate": 0.01, "recovery_rate": 0.2}
        high = {"initial_susceptible": 500, "infection_rate": 0.05, "recovery_rate": 0.1}
        self.refuse(code + "\nCONTROLS = {}\n".format([(low, 0.0, 0.01), (high, 0.02, 0.3)]), "")      # which gate stops it depends on chance

    def test_controls_catch_a_wrong_mechanism(self):
        code = experimenter.extract(GOOD)
        self.assertEqual(len(experimenter.trial(self.tmp, self.tmp / "ok", code, self.cfg)["controls"]), 2)
        self.refuse(code.replace("t += dt", "t += 2 * dt"), "a control failed")
        self.refuse(code.replace("0.19, 0.21", "0.0, 5.0"), "overlap")

    def test_referee_can_stop_it(self):
        class Referee:
            def complete(self, system, messages):
                return '{"flaw": "It simulates SIR, not SIRS.", "fatal": true}'
        self.assertIn("not SIRS", experimenter.review(Referee(), "gap", "code"))


class Simulators(unittest.TestCase):
    def test_every_simulator_reproduces_known_theory(self):
        for name in blocks.CATALOGUE:
            for case in blocks.validate(name):
                self.assertTrue(case["ok"], (name, case))

    def test_catalogue_matches_the_code(self):
        for name, entry in blocks.CATALOGUE.items():
            inputs = signature(blocks.BLOCKS[name]).parameters
            self.assertEqual(set(entry["ranges"]), set(inputs))
            for key, (low, high) in entry["ranges"].items():
                self.assertTrue(low <= inputs[key].default <= high, (name, key))
            for word in list(inputs) + entry["outputs"]:
                self.assertIn(word, blocks.WORDS)

    def test_bad_choices_are_refused_with_the_reason(self):
        good = {"simulator": "reaction_front", "vary": {"growth": [0.5, 4], "diffusion": [1, 5]}, "output": "speed"}
        plan = experimenter.configure(json.dumps(good))
        self.assertEqual(plan["fixed"], {"cooperation": 0.0, "wind": 0.0})
        for change, why in (({"simulator": "warp"}, "choose one of"), ({"output": "mass"}, "choose one of: speed"),
                            ({"vary": {"growth": [0.5, 9]}}, "[0.1, 5]"), ({"vary": {"heat": [0, 1]}}, "its inputs are"),
                            ({"vary": {"growth": [1, 1.1]}}, "too narrow"), ({"fixed": {"wind": 7}}, "[-0.2, 1]"),
                            ({"vary": ["growth"]}, "must look like"), ({"vary": {}}, "not 0")):
            with self.assertRaises(experimenter.Rejected) as caught:
                experimenter.configure(json.dumps(dict(good, **change)))
            self.assertIn(why, str(caught.exception))
        with self.assertRaises(experimenter.NoBlock):
            experimenter.configure('{"simulator": "none", "why": "no such process"}')

    def test_referee_refuses_an_experiment_that_misses_the_point(self):
        plan = experimenter.configure('{"simulator": "random_walk", "vary": {"bias": [0, 0.9]}, "output": "drift"}')
        model = Scripted()

        def objection(*places):
            model.fit = json.dumps({"parts": [{"part": "part {}".format(i), "where": w} for i, w in enumerate(places)]})
            return experimenter.relevant(model, "gap", plan)
        self.assertEqual(objection("bias", "measured"), "")
        self.assertEqual(objection("varied input: bias", "built in"), "")
        self.assertIn("leaves out: part 1", objection("bias", "missing"))
        self.assertIn("leaves out: part 0", objection("missing (bias is related)"))
        self.assertIn("leaves out: part 0", objection("persistence"))         # an input that is not varied
        self.assertIn("varies nothing", objection("built in", "measured"))
        model.fit = "I think it is fine."
        self.assertIn("no usable answer", experimenter.relevant(model, "gap", plan))


class Effects(unittest.TestCase):
    def check(self, body, directions=None):
        """Plan from 40 measurements, then test with the sandboxed simulation."""
        code = "import random\nVARIABLES = {'a': (0.0, 1.0), 'b': (0.0, 1.0)}\nOUTPUT = 'y'\ndef experiment(a, b):\n    return " + body
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, str(tmp), True)
        scope = {}
        exec(code, scope)
        random.seed(1)
        ledger = Ledger(tmp / "ledger.jsonl")
        ledger.add("open", variables=["a", "b"], limits=[[0, 1], [0, 1]], output="y")
        for x in np.random.default_rng(0).random((40, 2)):
            ledger.add("observe", x=x.tolist(), y=scope["experiment"](*x), purpose="explore")
        plan = effects.plan(tmp, 5)
        plan["directions"].update(directions or {})
        return effects.test(tmp, tmp / "run", code, plan, {"code_timeout": 20, "code_memory_mb": 2048})

    def test_directions_prediction_and_best_settings(self):
        r = self.check("3 * a - b + 0.5 * a * b")
        self.assertEqual([(e["said"], e["held"]) for e in r["effects"]], [("raises", True), ("lowers", True)])
        self.assertGreater(r["explained"], 0.95)
        self.assertEqual(effects.solution(r)["largest"]["settings"], {"a": 1.0, "b": 0.0})

    def test_wrong_or_empty_statements_do_not_hold(self):
        r = self.check("3 * a - b", {"a": "lowers"})
        self.assertEqual([e["held"] for e in r["effects"]], [False, True])
        r = self.check("(a - 0.5) * (b - 0.5)")                 # the direction depends on the other input
        self.assertFalse(effects.held(r))
        self.assertFalse(effects.held(self.check("1.0")))
        noise = [self.check("random.gauss(0, 1)", {"a": "raises", "b": "raises"}) for _ in range(5)]
        self.assertLessEqual(sum(e["held"] for r in noise for e in r["effects"]), 1)


class Loop(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, str(self.tmp), True)
        self.project = Project.init(self.tmp / "p")
        self.addCleanup(self.project.store.close)
        self.written = True          # may the model write its own simulation?
        for name, value in (("bulk", lambda *a: corpus()), ("count", lambda *a: 2)):
            patch = mock.patch.object(autopilot, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def pilot(self, model, **options):
        options.setdefault("autonomous", True)
        return autopilot.Autopilot(self.project, dict(self.project.config(), write_simulations=self.written), "yeast biology", model, say=lambda s: None,
                                   budget=60, **options)

    def test_rejects_bad_drafts_then_answers_replicates_and_writes(self):
        model = Scripted(FORMULA, FLAT, GOOD)
        path = self.pilot(model).run()
        asked = "\n".join(model.asked)
        self.assertIn("no loop", asked)
        self.assertIn("barely changes", asked)
        text = path.read_text()
        for expected in ("## Solution", "an independent repeat agreed", "smallest duration", "more speed lowers duration", "2 earlier draft(s)",
                         "not tested; a specialist", "does not close the gap"):
            self.assertIn(expected, text)
        claims = self.project.store.rows("SELECT * FROM claims")
        self.assertTrue(claims and all(c["status"] == "preliminary" for c in claims))
        Ledger(self.project.root / "research" / "yeast-biology" / "ledger.jsonl")      # still intact

    def test_configures_a_tested_simulator_and_finds_its_law(self):
        plan = {"simulator": "reaction_front", "vary": {"growth": [0.5, 4], "diffusion": [0.5, 5]}, "output": "speed",
                "why": "invasion speed"}
        model = Scripted(plans=[json.dumps(dict(plan, output="mass")), json.dumps(plan)])
        path = self.pilot(model).run()
        text = path.read_text()
        self.assertTrue(any("choose one of: speed" in a for a in model.asked))
        for expected in ("How does the speed of the front depend on the growth rate and diffusion coefficient",
                         "Fisher wave speed", "come with the simulator", "may already be known", "## Solution"):
            self.assertIn(expected, text)
        row = self.project.store.row("SELECT dir FROM experiments ORDER BY id")
        verdict = Ledger(self.project.root / row["dir"] / "ledger.jsonl").of("verdict")[0]
        law = Model.load(verdict["law"])
        for growth, diffusion in ((1, 1), (3, 2), (0.6, 4)):       # theory: 2 * sqrt(growth * diffusion)
            self.assertAlmostEqual(law.predict(np.array([[growth, diffusion]], float))[0] /
                                   (2 * (growth * diffusion) ** 0.5), 1, delta=0.08)

    def test_a_result_of_other_code_with_the_same_name_is_not_reused(self):
        """This once put the verdict of an old, broken simulation into a new study."""
        pilot = self.pilot(None)
        first = pilot.experiment(experimenter.extract(GOOD), "same-name", 40)
        self.assertEqual(pilot.experiment(experimenter.extract(GOOD), "same-name", 40), first)
        other = experimenter.extract(GOOD).replace("0.002", "0.004")
        self.assertNotEqual(pilot.experiment(other, "same-name", 40), first)

    def test_answers_without_a_formula_when_the_repeat_disagrees(self):
        with mock.patch.object(autopilot, "reproduce", lambda *a: "NOT replicated."):
            text = self.pilot(Scripted(GOOD)).run().read_text()
        self.assertNotIn("LAW FOUND", text)
        self.assertNotIn("it found `", text)
        for expected in ("None that can be trusted", "more distance raises duration", "## Solution"):
            self.assertIn(expected, text)

    def test_leaves_problems_it_cannot_reach_and_says_so(self):
        self.written = False
        plan = json.dumps({"simulator": "reaction_front", "vary": {"growth": [0.5, 4]}, "output": "speed"})
        model = Scripted(plans=[plan, plan])                   # then "none" for every other gap
        model.fit = '{"parts": [{"part": "membrane tension", "where": "missing"}]}'
        path = self.pilot(model, max_gaps=1).run()
        outcomes = Ledger(path.parent / "ledger.jsonl").of("outcome")
        self.assertGreater(len(outcomes), 1)                   # none of them used up the one try
        self.assertEqual({o["status"] for o in outcomes}, {"out_of_reach"})
        self.assertIn("leaves out: membrane tension", outcomes[0]["reason"])
        self.assertIn("claims nothing", path.read_text())
        self.assertIn("questions could be answered", path.read_text().splitlines()[0])
        self.assertNotIn("under controlled conditions", path.read_text())
        self.assertEqual(self.project.store.rows("SELECT * FROM experiments"), [])

    def test_changes_direction_when_no_experiment_works(self):
        path = self.pilot(Scripted(*["no code"] * 6), max_gaps=2).run()
        ledger = Ledger(path.parent / "ledger.jsonl")
        labels = [d["label"] for d in ledger.of("decide")]
        self.assertEqual(len(set(labels)), 2)
        self.assertIn("the question stays open", path.read_text())

    def test_stopped_run_repeats_no_finished_stage(self):
        with self.assertRaises(KeyboardInterrupt):
            self.pilot(Scripted(FLAT, KeyboardInterrupt())).run()
        model = Scripted(GOOD)
        self.pilot(model).run()
        self.assertEqual(len(model.asked), 3)                 # judged already; a choice, a draft and its review
        silent = Scripted()
        self.pilot(silent).run()                              # everything is on record now
        self.assertEqual(silent.asked, [])

    def test_without_a_model_it_proposes_only(self):
        text = self.pilot(None).run().read_text()
        self.assertIn("a proposal, not a result", text)
        self.assertEqual(self.project.store.rows("SELECT * FROM experiments"), [])

    def test_no_code_runs_without_consent(self):
        from scientist.tools import ToolError
        with self.assertRaises(ToolError):
            self.pilot(Scripted(GOOD), autonomous=False, approve=lambda a, c: False).run()
        with mock.patch("scientist.sandbox.isolation", return_value=([], "none")):
            with self.assertRaises(ToolError):
                self.pilot(Scripted(GOOD))


if __name__ == "__main__":
    unittest.main()
