"""Run with: python -m unittest discover -s tests"""
import unittest
from unittest import mock

from scientist import cli, models


class Contact(unittest.TestCase):
    def check(self, complete):
        adapter = mock.Mock(complete=complete)
        with mock.patch.object(models, "create", return_value=adapter):
            return cli.doctor(contact=True), cli.doctor()

    def test_reports_an_answer_and_contacts_only_when_asked(self):
        complete = mock.Mock(return_value="ready")
        asked, _ = self.check(complete)
        self.assertIn("(answered)", asked)
        self.assertEqual(complete.call_count, 1)

    def test_reports_a_dead_server(self):
        asked, _ = self.check(mock.Mock(side_effect=models.ModelError("connection refused")))
        self.assertIn("did not answer: connection refused", asked)


if __name__ == "__main__":
    unittest.main()
