"""The whole job: read a field, find gaps, decide, experiment, conclude, write.

Every stage and decision goes into a hash-chained ledger. A stopped run repeats
nothing: finished stages are read back from the ledger."""
from __future__ import annotations

import datetime
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .. import sandbox
from ..discovery import run as discovery
from ..discovery.ledger import Ledger
from ..discovery.worlds import WorldError
from ..models import ModelError
from ..project import Project
from ..tools import ToolError, reproduce
from . import decide, effects, experimenter, gaps, paper
from .reading import OPEN_WORDS, Field, bulk, count


class Autopilot:
    def __init__(self, project: Project, cfg: Dict[str, Any], topic: str, model: Any = None,
                 autonomous: bool = False, approve: Optional[Callable[[str, str], bool]] = None,
                 say: Callable[[str], None] = print, budget: int = 80, max_gaps: int = 3):
        self.project, self.cfg, self.topic, self.model = project, cfg, " ".join(topic.split()), model
        self.slug = re.sub(r"[^a-z0-9]+", "-", self.topic.lower()).strip("-")[:40] or "topic"
        self.dir = project.root / "research" / self.slug
        self.dir.mkdir(parents=True, exist_ok=True)
        self.ledger = Ledger(self.dir / "ledger.jsonl")
        self.cache = project.dir / "cache"
        self.say, self.budget, self.max_gaps = say, budget, max_gaps
        self.autonomous, self.ask = autonomous, approve or (lambda a, c: False)
        if autonomous and sandbox.isolation(project.root, self.dir)[1] == "none":
            raise ToolError("Autonomous mode needs a sandbox (macOS, or Linux with bwrap), because it runs "
                            "code nobody has read. Run without --autonomous to approve each experiment.")

    def approve(self, action: str, content: str) -> bool:
        return True if self.autonomous else self.ask(action, content)

    def once(self, kind: str, key: str, make: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
        """The recorded outcome of a stage, or its outcome now, recorded."""
        for entry in self.ledger.of(kind):
            if entry["key"] == key:
                return entry
        return self.ledger.add(kind, key=key, **make())["data"]

    # -- the loop
    def run(self) -> Path:
        self.say("Reading the field: " + self.topic)
        field = self.read()
        found = self.once("gaps", "all", lambda: self.find(field))["options"]
        if not found:
            raise ToolError("Too little literature was found on this topic to map it. Try a broader topic.")
        self.say("Mapped {} concepts in {} papers. Candidates: {} open problems stated by researchers, {} missing links".format(
            len(field.concepts), len(field.papers), sum(o["kind"] == "stated" for o in found),
            sum(o["kind"] == "pair" for o in found)))
        for option in found:
            if option["kind"] == "stated":
                option["count"] = None
                continue
            seen = self.once("check", option["label"], lambda o=option: {"count": count(
                '"{}" AND "{}"'.format(o["a"], o["b"]), self.cache)})["count"]
            option["count"], option["openness"] = seen, 1 / (1 + seen / 5)
        if self.model is not None:
            self.say("Judging which gaps are meaningful...")
            views = self.once("judge", "all", lambda: {"views": decide.judged(self.model, self.topic, found)})["views"]
            for option, view in zip(found, views):
                if view["meaning"] is not None:
                    option["meaning"] = 0.05 + 0.095 * view["meaning"]
                if view["testable"] is not None:         # its opinion and the field's habits, averaged
                    option["answerable"] = 0.5 * option["answerable"] + 0.05 * view["testable"]
        left, tried = list(found), []
        # Problems found to be out of reach cost little, so they do not use up a try.
        while left and len(tried) < 10 and sum(
                o["result"]["status"] != "out_of_reach" for o in tried) < self.max_gaps:
            key = str(len(tried) + 1)
            choice = self.once("decide", key, lambda: self.pick(left))
            option = next(o for o in left if o["label"] == choice["label"])
            left.remove(option)
            tried.append(option)
            self.say("\nDECISION {}: study {}\n  because it {}; it wins in {:.0%} of weightings".format(
                key, choice["label"], choice["reason"], choice["robust"]))
            result = self.investigate(field, option, key)
            option["result"] = result
            if result["status"] in ("answered", "no_means"):
                break
            self.say("  changing direction: " + result["reason"])
        path = paper.write(self, field, found, tried)
        self.ledger.add("paper", path=str(path.relative_to(self.project.root)))
        last = tried[-1]["result"]
        self.project.append("memory.md", "Research on '{}': chose {}; outcome: {}".format(
            self.topic, tried[-1]["label"], last["status"]))
        return path

    def read(self) -> Field:
        year = self.once("start", "topic", lambda: {"topic": self.topic, "date": datetime.date.today().isoformat(),
                                                    "autonomous": self.autonomous})["date"][:4]
        papers = bulk(self.topic, None, None, 2, self.cache)
        fresh = bulk(self.topic, "{}-01-01".format(int(year) - 2), None, 1, self.cache)
        # Recent papers whose abstracts say that something is not known.
        fresh += bulk('"{}" AND {}'.format(self.topic, OPEN_WORDS), "{}-01-01".format(int(year) - 5), None, 1, self.cache)
        seen = {p["title"].lower() for p in papers}
        for paper_ in fresh:
            if paper_["title"].lower() not in seen:
                seen.add(paper_["title"].lower())
                papers.append(paper_)
        if len(papers) < 60:
            raise ToolError("Only {} papers with abstracts match '{}'. Use a broader or more usual phrase.".format(
                len(papers), self.topic))
        self.once("read", "corpus", lambda: {"papers": len(papers),
                                             "years": [min(p["year"] or 9999 for p in papers),
                                                       max(p["year"] or 0 for p in papers)]})
        return Field(self.topic, papers)

    def find(self, field: Field, most: int = 8) -> Dict[str, Any]:
        year = int(self.ledger.of("start")[0]["date"][:4])
        options = []
        for gap in gaps.stated(field, year):
            ranked = sorted(gap["concepts"], key=lambda c: field.frequency[c])
            a = ranked[0]
            b = next((c for c in ranked[1:] if not set(c.split()) & set(a.split())), ranked[1])
            around = sorted(set(field.where[a] + field.where[b]))
            options.append({
                "kind": "stated", "label": "open problem: {} / {}".format(a, b), "a": a, "b": b, "text": gap["text"],
                "bridges": gaps.bridges(field, a, b), "promise": gap["promise"], "openness": gap["fresh"],
                "answerable": decide.computable([field.papers[n]["abstract"] for n in around]),
                "evidence": 1.0, "meaning": 0.7,
                "quotes": [{"paper": gap["paper"], "text": gap["text"]}]})
        table = gaps.candidates(field)
        score = gaps.promise(table["X"])
        mentions: Dict[str, List[Dict[str, Any]]] = {}
        for gap in field.stated_gaps():
            for concept in gap["concepts"]:
                mentions.setdefault(concept, []).append(gap)
        used: Dict[str, int] = {}
        room = len(options) + most
        ceiling = float(score.max()) if len(score) else 1.0
        for i in np.argsort(-score):
            a, b = table["pairs"][i]
            if used.get(a, 0) >= 2 or used.get(b, 0) >= 2:        # keep the options varied
                continue
            link = gaps.bridges(field, a, b)
            if not link:
                continue
            used[a], used[b] = used.get(a, 0) + 1, used.get(b, 0) + 1
            around = sorted(set(field.where[a] + field.where[b]))
            quotes = sorted(mentions.get(a, []) + mentions.get(b, []), key=lambda g: -g["weight"])[:3]
            weight = sum(g["weight"] for g in mentions.get(a, []) + mentions.get(b, []))
            options.append({
                "kind": "pair", "label": "{} + {}".format(a, b), "a": a, "b": b, "bridges": link, "text": "",
                "meaning": 0.35,
                "promise": float(score[i]) / ceiling, "probability": float(score[i]),
                "answerable": decide.computable([field.papers[n]["abstract"] for n in around]),
                "evidence": 0.5 + 0.5 * weight / (weight + 2),
                "quotes": [{"paper": g["paper"], "text": g["text"]} for g in quotes]})
            if len(options) == room:
                break
        return {"options": options}

    def pick(self, options: List[Dict[str, Any]]) -> Dict[str, Any]:
        made = decide.choose(options)
        ranked = sorted(options, key=lambda o: -o["utility"])
        return {"label": options[made["choice"]]["label"], "robust": made["robust"], "reason": made["reason"],
                "table": [{k: o[k] for k in ("label", "count", "utility") + decide.FACTORS} for o in ranked]}

    # -- answering the chosen question
    def investigate(self, field: Field, option: Dict[str, Any], key: str) -> Dict[str, Any]:
        if self.model is None:
            return self.once("outcome", key, lambda: {
                "status": "no_means", "reason": "no language model is configured to write the experiment"})
        made = self.once("design", key, lambda: self.design(field, option, key))
        if made.get("lacks"):
            return self.once("outcome", key, lambda: {
                "status": "out_of_reach", "reason": "no tested simulator covers it: " + made["lacks"]})
        if "code" not in made:
            return self.once("outcome", key, lambda: {
                "status": "rejected", "reason": "no usable experiment after {} attempts ({})".format(
                    len(made["rejected"]), made["rejected"][-1])})
        self.say("  question: " + made["question"])
        experiment = self.experiment(made["code"], "{}-{}".format(self.slug[:24], key), self.budget)
        run_dir = self.project.root / self.project.store.row("SELECT dir FROM experiments WHERE id=?", (experiment,))["dir"]
        verdict, replicated = Ledger(run_dir / "ledger.jsonl").of("verdict")[0], None
        while True:
            step = self.once("step", "{}.{}".format(key, replicated), lambda: dict(
                decide.next_step(verdict["verdict"], replicated), verdict=verdict["verdict"], experiment=experiment))
            self.say("  result: {} {}\n  next: {} ({})".format(
                verdict["verdict"], verdict.get("formula", ""), step["action"].replace("_", " "), step["reason"]))
            if step["action"] != "replicate":
                break
            replicated = "NOT replicated" not in self.once("replicate", key, lambda: {
                "text": reproduce(self.project, self.cfg, experiment)})["text"]
        try:
            # The plan is on record before anything in it is measured.
            planned = self.once("plan", key, lambda: effects.plan(run_dir, 100 + int(key)))
            tested = self.once("effects", key, lambda: effects.test(
                self.project.root, self.dir / ("effects-" + key), made["code"], planned, self.cfg))
        except WorldError as exc:
            why = str(exc)
            return self.once("outcome", key, lambda: {"status": "unreliable", "reason": why, "experiment": experiment,
                                                      "verdict": verdict["verdict"], "replicated": replicated})
        for line in effects.sentences(tested, planned["output"], str):
            self.say("    " + line)
        answered = replicated is True or effects.held(tested)
        return self.once("outcome", key, lambda: {
            "status": "answered" if answered else "unreliable", "experiment": experiment, "verdict": verdict["verdict"],
            "replicated": replicated, "reason": "a formula held in an independent repeat" if replicated else
            "statements committed beforehand held on fresh measurements" if answered else
            "neither a formula nor a direction held on fresh measurements"})

    def design(self, field: Field, option: Dict[str, Any], key: str, attempts: int = 3) -> Dict[str, Any]:
        """Configure a tested simulator; write a new one only if none fits."""
        gap = option["text"] or "How {} and {} are related is not known.".format(option["a"], option["b"])
        ask = experimenter.request(self.topic, option, [q["text"] for q in option["quotes"]])
        rejected: List[str] = []
        objections: List[str] = []

        def attempt(system: str, task: str, number: int, make: Callable[[str], Dict[str, Any]]) -> Optional[Dict[str, Any]]:
            messages = [{"role": "user", "content": task}]
            for _ in range(number):
                reply = self.model.complete(system, messages)
                try:
                    return make(reply)
                except experimenter.Rejected as exc:
                    rejected.append(str(exc)[:300])
                    self.say("  rejected its draft {}: {}".format(len(rejected), str(exc)[:160]))
                    messages = messages[:1] + [
                        {"role": "assistant", "content": reply[-6000:] or "(empty)"},
                        {"role": "user", "content": "Rejected: {}. Correct it and reply again in full.".format(exc)}]
            return None

        def test(code: str, tested: bool) -> Dict[str, Any]:
            if not self.approve("test an experiment about {}".format(option["label"]), code):
                raise ToolError("The researcher did not approve the experiment")
            return experimenter.trial(self.project.root, self.dir / "draft-{}-{}".format(key, len(rejected) + 1),
                                      code, self.cfg, tested)

        def configured(reply: str) -> Dict[str, Any]:
            plan = experimenter.configure(reply)
            objection = experimenter.relevant(self.model, gap, plan)
            if objection:
                objections.append(objection)
                if len(objections) == 2:                 # a second plan missed it too: stop forcing a fit
                    raise experimenter.NoBlock(objection)
                raise experimenter.Rejected(objection + ". Vary an input that is this very thing, or reply with "
                                            "simulator \"none\" if no simulator has it")
            for note in plan["trimmed"]:
                self.say("  " + note)
            code = experimenter.assemble(plan)
            passed = test(code, True)
            passed["controls"] = experimenter.proven(plan["simulator"])
            return dict(experimenter.inspect(code), code=code, rejected=rejected, simulator=plan["simulator"],
                        fixed=plan["fixed"], why=plan["why"],
                        trimmed=plan["trimmed"], **passed)

        def written(reply: str) -> Dict[str, Any]:
            code = experimenter.extract(reply)
            meaning = experimenter.inspect(code)
            passed = test(code, False)
            flaw = experimenter.review(self.model, gap, code)
            if flaw:
                raise experimenter.Rejected("a referee found a fatal flaw: " + flaw)
            return dict(meaning, code=code, rejected=rejected, **passed)

        self.say("  choosing an experiment...")
        try:
            made = attempt(experimenter.menu(), ask, attempts, configured)
        except experimenter.NoBlock as exc:
            if not self.cfg.get("write_simulations"):
                return {"rejected": rejected, "lacks": str(exc)[:300]}
            self.say("  no tested simulator fits ({}); writing one...".format(str(exc)[:160]))
            made = attempt(experimenter.PROMPT, ask + experimenter.WRITE, attempts, written)
        return made or {"rejected": rejected}

    def experiment(self, code: str, name: str, budget: int) -> int:
        """Run a discovery, or continue the one a stopped run left behind."""
        for row in self.project.store.rows("SELECT * FROM experiments WHERE name=? ORDER BY id DESC", ("Discovery: " + name,)):
            folder = self.project.root / row["dir"]
            # The name is not enough: another topic, or an earlier design, may have used it.
            if not (folder / "discovery.json").exists() or (folder / "experiment.py").read_text(encoding="utf-8") != code:
                continue
            if row["exit_code"] is None:
                discovery.proceed(self.project, self.cfg, row["id"], lambda s: self.say("    " + s))
            return row["id"]
        path = self.dir / (name + ".py")
        path.write_text(code, encoding="utf-8")
        discovery.start(self.project, self.cfg, path, self.approve, budget=budget, model_written=True,
                        say=lambda s: self.say("    " + s))
        return self.project.store.row("SELECT id FROM experiments WHERE name=? ORDER BY id DESC",
                                      ("Discovery: " + name,))["id"]


def model_or_none(cfg: Dict[str, Any]) -> Any:
    from .. import models
    try:
        return models.create(cfg)
    except ModelError:
        return None

