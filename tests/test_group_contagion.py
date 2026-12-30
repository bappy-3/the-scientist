"""Run with: python -m unittest discover -s tests"""
import unittest

from scientist.research.blocks import group_contagion


class Groups(unittest.TestCase):
    def test_groups_make_the_outcome_depend_on_the_start(self):
        small = group_contagion(pairwise=0.8, group=4, seeded=0.01)["endemic"]
        large = group_contagion(pairwise=0.8, group=4, seeded=0.3)["endemic"]
        self.assertLess(small, 0.001)
        self.assertGreater(large, 0.6)


if __name__ == "__main__":
    unittest.main()
