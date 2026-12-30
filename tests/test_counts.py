"""Run with: python -m unittest discover -s tests"""
import contextlib
import io
import unittest

from scientist import cli


class Counts(unittest.TestCase):
    def test_zero_and_nonsense_are_refused_with_a_reason(self):
        for argv in (["research", "x", "--max-gaps", "0"], ["research", "x", "--budget", "-5"],
                     ["benchmark", "--seeds", "two"]):
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
                cli.parser().parse_args(argv)
            self.assertIn("1 or more", err.getvalue())

    def test_normal_values_pass(self):
        self.assertEqual(cli.parser().parse_args(["research", "x", "--max-gaps", "2"]).max_gaps, 2)


if __name__ == "__main__":
    unittest.main()
