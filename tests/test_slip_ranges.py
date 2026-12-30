"""Run with: python -m unittest discover -s tests"""
import json
import unittest

from scientist.research import experimenter

PLAN = {"simulator": "reaction_front", "vary": {"growth": [0.5, 4], "diffusion": [1, 5]}, "output": "speed"}


def configure(**change):
    return experimenter.configure(json.dumps(dict(PLAN, **change)))


class Ranges(unittest.TestCase):
    def test_a_range_partly_outside_is_trimmed_and_recorded(self):
        plan = configure(vary={"growth": [0.5, 9]})
        self.assertEqual(plan["vary"]["growth"], (0.5, 5.0))
        self.assertEqual(plan["trimmed"], ["growth: [0.5, 9] trimmed to [0.5, 5]"])

    def test_a_range_wholly_outside_is_refused(self):
        with self.assertRaises(experimenter.Rejected):
            configure(vary={"growth": [6, 9]})


if __name__ == "__main__":
    unittest.main()
