"""Run with: python -m unittest discover -s tests"""
import shutil
import tempfile
import unittest
from pathlib import Path

from scientist import cli
from scientist.discovery.ledger import Ledger
from scientist.project import Project
from scientist.tools import ToolError


class VerifyResearch(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, str(self.tmp), True)
        self.project = Project.init(self.tmp / "p")
        self.addCleanup(self.project.store.close)
        folder = self.project.root / "research" / "epidemic-spreading"
        folder.mkdir(parents=True)
        self.path = folder / "ledger.jsonl"
        Ledger(self.path).add("start", key="topic", topic="epidemic spreading")

    def test_intact_and_altered(self):
        self.assertIn("Intact: 1 entries", cli.verify_research(self.project, "Epidemic spreading"))
        self.path.write_text(self.path.read_text().replace("epidemic spreading", "something else"))
        with self.assertRaises(ToolError):
            cli.verify_research(self.project, "epidemic spreading")

    def test_unknown_topic(self):
        with self.assertRaises(ToolError):
            cli.verify_research(self.project, "nothing here")


if __name__ == "__main__":
    unittest.main()
