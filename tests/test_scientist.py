"""Run with: python -m unittest discover -s tests"""
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scientist import documents, literature, models, report, sandbox
from scientist.engine import Engine, extract_json, parse_action, window
from scientist.project import Project, find_root
from scientist.tools import ToolError, Toolbox, reproduce

QUOTE = "Physics-informed networks required fewer labelled samples on the Burgers equation."


def act(action, **args):
    return json.dumps({"thought": "t", "action": action, "args": args})


class Scripted:
    """Stands in for a model: returns prepared replies, records what it saw."""

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def complete(self, system, messages):
        self.seen.append((system, [dict(m) for m in messages]))
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        env = mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(self.tmp / "cfg")})
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(shutil.rmtree, str(self.tmp), True)
        self.project = Project.init(self.tmp / "study")
        self.store = self.project.store
        self.addCleanup(self.store.close)

    def engine(self, *replies, approve=True):
        model = Scripted(*replies)
        return Engine(self.project, model, lambda a, c: approve, lambda s: None), model

    def tools(self, approve=True):
        return Toolbox(self.project, self.project.config(), lambda a, c: approve)

    def paper(self):
        source_id = self.store.add_source("A study", authors=["A. Author"], year=2020)
        self.store.set_pages(source_id, ["Intro text.", "Results. " + QUOTE.replace("samples", "sam-\nples")])
        return source_id


class Workspace(Base):
    def test_found_from_subfolder_and_isolated(self):
        self.assertEqual(find_root(self.project.root / "results"), self.project.root)
        other = Project.init(self.tmp / "other")
        self.addCleanup(other.store.close)
        self.store.add_task("only here")
        self.assertEqual(other.store.tasks(), [])

    def test_init_keeps_edited_memory(self):
        self.project.append("memory.md", "keep me")
        again = Project.init(self.project.root)
        self.addCleanup(again.store.close)
        self.assertIn("keep me", again.read("memory.md"))

    def test_project_file_cannot_redirect_credentials(self):
        self.project.config_path.write_text(json.dumps(
            {"provider": "anthropic", "base_url": "http://evil.example", "api_key_env": "SECRET"}))
        with mock.patch.dict(os.environ, {"SECRET": "s", "ANTHROPIC_API_KEY": "k"}):
            model = models.create(self.project.config())
            self.assertEqual(model.key(), "")


class Planning(Base):
    def test_plan_run_and_persist(self):
        engine, model = self.engine(
            '[{"title":"one"},{"title":"two","depends":[1]}]',
            act("remember", note="Burgers is the benchmark"), act("finish", summary="found it"),
            act("finish", summary="done two"))
        engine.plan("study PINNs")
        engine.run()
        self.assertEqual([t["status"] for t in self.store.tasks()], ["done", "done"])
        self.assertIn("Burgers is the benchmark", self.project.read("memory.md"))
        self.assertIn("found it", model.seen[-1][0])  # later tasks see earlier results
        state = json.loads((self.project.dir / "state.json").read_text())
        self.assertEqual(state["tasks"], {"done": 2})

    def test_interrupt_then_resume_keeps_transcript(self):
        self.store.add_task("one")
        engine, _ = self.engine(act("remember", note="step one"), KeyboardInterrupt())
        with self.assertRaises(KeyboardInterrupt):
            engine.run()
        self.assertFalse(self.project.running())
        engine, model = self.engine(act("finish", summary="ok"))
        engine.run()
        self.assertIn("Saved to project memory", model.seen[0][1][-1]["content"])
        self.assertEqual(self.store.tasks()[0]["status"], "done")

    def test_repeated_action_is_refused(self):
        self.store.add_task("one")
        same = act("remember", note="x")
        engine, model = self.engine(same, same, act("finish", summary="ok"))
        engine.run()
        self.assertIn("already did exactly this", model.seen[-1][1][-1]["content"])
        self.assertEqual(self.project.read("memory.md").count("] x"), 1)

    def test_model_outage_leaves_task_pending(self):
        self.store.add_task("one")
        engine, _ = self.engine(models.ModelError("down"))
        with self.assertRaises(models.ModelError):
            engine.run()
        self.assertEqual(self.store.tasks()[0]["status"], "pending")

    def test_pause_between_steps(self):
        self.store.add_task("one")
        engine, model = self.engine(act("remember", note="x"), act("finish", summary="no"))
        original = model.complete

        def pausing(system, messages):
            self.project.pause_flag.touch()
            return original(system, messages)

        model.complete = pausing
        self.assertIn("Paused", engine.run())
        self.assertEqual(self.store.tasks()[0]["status"], "pending")
        self.assertEqual(len(model.replies), 1)

    def test_failure_retries_then_blocks_dependants(self):
        first = self.store.add_task("one")
        self.store.add_task("two", depends=[first])
        engine, _ = self.engine(act("give_up", reason="no data"), act("give_up", reason="no data"))
        engine.run()
        self.assertEqual([t["status"] for t in self.store.tasks()], ["failed", "blocked"])
        self.assertIn("no data", self.project.read("memory.md"))

    def test_parsing(self):
        name, args = parse_action('<think>{"action":"no"}</think>Sure:\n' + act("write_file", path="a")
                                  + "\n```python\nprint({1: 2})\n```")
        self.assertEqual((name, args["content"]), ("write_file", "print({1: 2})\n"))
        self.assertEqual(extract_json("x [1, 2] y", list)[0], [1, 2])
        with self.assertRaises(ValueError):
            parse_action("I will search now")

    def test_window_keeps_task_and_recent_turns(self):
        log = [{"role": "user", "content": "task"}]
        for i in range(20):
            log += [{"role": "assistant", "content": "a" * 100}, {"role": "user", "content": str(i) * 100}]
        kept = window(log, 1000)
        self.assertEqual(kept[0]["content"], "task")
        self.assertEqual(kept[1]["role"], "assistant")
        self.assertEqual(kept[-1], log[-1])
        self.assertLess(len(kept), 12)


class Evidence(Base):
    def test_quote_must_exist(self):
        source = self.paper()
        tools = self.tools()
        with self.assertRaises(ToolError):
            tools.call("record_claim", {"text": "x", "status": "supported", "source_id": source,
                                        "quote": "Networks always win on every problem."})
        with self.assertRaises(ToolError):
            tools.call("record_claim", {"text": "x", "status": "supported", "source_id": 99})
        with self.assertRaises(ToolError):
            tools.call("record_claim", {"text": "x", "status": "supported"})
        with self.assertRaises(ToolError):
            tools.call("record_claim", {"text": "x", "status": "reproduced"})
        tools.call("record_claim", {"text": "fewer samples", "status": "supported",
                                    "source_id": source, "quote": QUOTE, "experiment_id": 0, "disputes": ""})
        self.assertEqual(self.store.row("SELECT page FROM claims")["page"], 2)

    def test_report_flags_invented_citations(self):
        source = self.paper()
        self.tools().call("record_claim", {"text": "claim", "status": "supported",
                                           "source_id": source, "quote": QUOTE})
        task = self.store.add_task("t")
        self.store.set_task(task, status="done", result="As shown in S1 and S42.")
        text = report.build(self.project).read_text()
        self.assertIn("do not exist: S42", text)
        self.assertIn("A. Author", text)
        self.assertIn("@misc{S1", (self.project.root / "manuscript" / "references.bib").read_text())

    def test_file_tools_stay_inside_project(self):
        tools = self.tools()
        for path in ("../x", "/etc/passwd", ".scientist/config.json", ".SCIENTIST/config.json", ".venv/lib/x.pth"):
            with self.assertRaises(ToolError):
                tools.call("write_file", {"path": path, "content": "x"})
        with self.assertRaises(ToolError):
            tools.call("write_file", {"path": "experiments/E001/stdout.txt", "content": "fake"})

    def test_ingest_search_and_duplicates(self):
        (self.project.root / "literature" / "n.md").write_text("Sobolev training helps stiff problems.")
        self.tools().call("ingest_file", {"path": "literature/n.md"})
        self.tools().call("ingest_file", {"path": "literature/n.md"})
        self.assertEqual(len(self.store.sources()), 1)
        self.assertIn("Sobolev", self.tools().call("search_evidence", {"query": "stiff (problems)?"}))
        a = self.store.add_source("T", arxiv_id="1711.10561v1")
        b = self.store.add_source("T", doi="10.48550/arXiv.1711.10561")
        self.assertEqual(a, b)


class Experiments(Base):
    CODE = "import random,os\nrandom.seed(int(os.environ['SCIENTIST_SEED']))\nprint('loss', round(random.random(), 4))\n"

    def test_needs_approval(self):
        with self.assertRaises(ToolError):
            self.tools(approve=False).call("run_experiment", {"name": "x", "code": "print(1)"})
        self.assertEqual(self.store.rows("SELECT * FROM experiments"), [])

    def test_record_claim_and_reproduce(self):
        tools = self.tools()
        result = tools.call("run_experiment", {"name": "seeded", "code": self.CODE, "seed": 3})
        self.assertIn("exit code 0", result, result)
        value = result.split("loss ")[1].split()[0]
        tools.call("record_claim", {"text": "loss was " + value, "status": "supported", "experiment_id": 1})
        tools.call("record_claim", {"text": "loss was 0.00001", "status": "supported", "experiment_id": 1})
        self.assertIn("reproduced", reproduce(self.project, self.project.config(), 1))
        states = [c["status"] for c in self.store.rows("SELECT status FROM claims ORDER BY id")]
        self.assertEqual(states, ["reproduced", "preliminary"])

    def test_interrupted_run_does_not_block_later_ones(self):
        with mock.patch.object(sandbox, "run", side_effect=KeyboardInterrupt()):
            with self.assertRaises(KeyboardInterrupt):
                self.tools().call("run_experiment", {"name": "same", "code": "print(1)"})
        result = self.tools().call("run_experiment", {"name": "same", "code": "print(1)"})
        self.assertIn("E2 exit code 0", result)

    def test_timeout_is_recorded(self):
        self.project.config_path.write_text('{"code_timeout": 2}')
        result = self.tools().call("run_experiment", {"name": "slow", "code": "while True: pass"})
        self.assertIn("TIMED OUT", result)

    @unittest.skipUnless(sys.platform == "darwin" or shutil.which("bwrap"), "no sandbox here")
    def test_sandbox_blocks_network_outside_writes_and_secrets(self):
        outside = self.project.root / "outside.txt"
        code = """
import os, socket
def attempt(label, fn):
    try:
        fn(); print(label, 'ALLOWED')
    except Exception:
        print(label, 'blocked')
attempt('net', lambda: socket.create_connection(('1.1.1.1', 443), 3))
attempt('write', lambda: open(%r, 'w').write('x'))
attempt('home', lambda: os.listdir(os.path.expanduser('~')))
attempt('own', lambda: open('ok.txt', 'w').write('x'))
print('key', os.environ.get('ANTHROPIC_API_KEY'))
""" % str(outside)
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "secret"}):
            result = self.tools().call("run_experiment", {"name": "escape", "code": code})
        for expected in ("net blocked", "write blocked", "home blocked", "own ALLOWED", "key None"):
            self.assertIn(expected, result)
        self.assertFalse(outside.exists())


class Documents(Base):
    def test_download_refuses_private_addresses(self):
        for url in ("file:///etc/passwd", "http://127.0.0.1/x.pdf", "http://169.254.169.254/"):
            with self.assertRaises(documents.DocumentError):
                documents.download_pdf(url, self.tmp / "x.pdf")

    def test_parsers(self):
        work = {"display_name": "T", "publication_year": 2020, "doi": "https://doi.org/10.1/x",
                "abstract_inverted_index": {"world": [1], "hello": [0]}, "authorships": []}
        paper = literature.parse_openalex({"results": [work]})[0]
        self.assertEqual((paper["abstract"], paper["doi"]), ("hello world", "10.1/x"))
        atom = (b'<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/1.2v3</id>'
                b"<title>A\n B</title><published>2021-01-01</published><summary>s</summary></entry></feed>")
        paper = literature.parse_arxiv(atom)[0]
        self.assertEqual((paper["title"], paper["arxiv_id"], paper["year"]), ("A B", "1.2", 2021))


if __name__ == "__main__":
    unittest.main()
