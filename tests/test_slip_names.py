"""Run with: python -m unittest discover -s tests"""
import json
import unittest

from scientist.research import experimenter

PLAN = {"simulator": "reaction_front", "vary": {"growth": [0.5, 4], "diffusion": [1, 5]}, "output": "speed"}


def configure(**change):
    return experimenter.configure(json.dumps(dict(PLAN, **change)))


class DescriptiveNames(unittest.TestCase):
    def test_the_description_of_an_input_names_it(self):
        plan = experimenter.configure(json.dumps({
            "simulator": "epidemic", "vary": {"contacts_per_person": [4, 16]}, "output": "attack"}))
        self.assertIn("contacts", plan["vary"])

    def test_nothing_is_guessed(self):
        with self.assertRaises(experimenter.Rejected):
            configure(vary={"growthh": [0.5, 4]})


if __name__ == "__main__":
    unittest.main()
