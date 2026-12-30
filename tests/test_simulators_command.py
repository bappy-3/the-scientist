"""Run with: python -m unittest discover -s tests"""
import contextlib
import io
import unittest

from scientist import cli
from scientist.research.blocks import CATALOGUE


class Listing(unittest.TestCase):
    def test_lists_every_simulator(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["simulators"]), 0)
        for name in CATALOGUE:
            self.assertIn(name, out.getvalue())


if __name__ == "__main__":
    unittest.main()
