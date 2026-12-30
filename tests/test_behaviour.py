"""Run with: python -m unittest discover -s tests"""
import unittest

from scientist.research.blocks import behaving_epidemic


class Behaviour(unittest.TestCase):
    def test_caution_lowers_the_outbreak(self):
        calm, careful = behaving_epidemic(), behaving_epidemic(caution=50)
        self.assertLess(careful["peak"], calm["peak"] / 2)
        self.assertLess(careful["attack"], calm["attack"])

    def test_late_reaction_allows_a_higher_peak(self):
        self.assertGreater(behaving_epidemic(caution=50, memory=30)["peak"], behaving_epidemic(caution=50)["peak"])


if __name__ == "__main__":
    unittest.main()
