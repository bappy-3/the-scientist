"""Run with: python -m unittest discover -s tests"""
import contextlib
import io
import unittest

from scientist import cli


class Doctor(unittest.TestCase):
    def test_reports_each_part(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["doctor"]), 0)
        for word in ("Python:", "Sandbox:", "Model:", "Network:"):
            self.assertIn(word, out.getvalue())


if __name__ == "__main__":
    unittest.main()
