"""Run with: python -m unittest discover -s tests"""
import json
import unittest

from scientist.research import experimenter

PLAN = {"simulator": "reaction_front", "vary": {"growth": [0.5, 4], "diffusion": [1, 5]}, "output": "speed"}


def configure(**change):
    return experimenter.configure(json.dumps(dict(PLAN, **change)))


class SingleValues(unittest.TestCase):
    def test_a_one_item_list_is_read_as_its_value(self):
        self.assertEqual(configure(fixed={"wind": [0.5]})["fixed"]["wind"], 0.5)

    def test_longer_lists_are_still_refused(self):
        with self.assertRaises(experimenter.Rejected):
            configure(fixed={"wind": [0.1, 0.5]})


if __name__ == "__main__":
    unittest.main()
