import unittest
from bloom.output_suite import load_suite, score_answer, select_items, regressions


class OutputSuiteTests(unittest.TestCase):
    def test_rules(self):
        self.assertTrue(score_answer(" Amber ", {"type": "exact", "answers": ["amber"]}))
        self.assertFalse(score_answer("amber and blue", {"type": "exact", "answers": ["amber"]}))
        self.assertTrue(score_answer('{"color":"blue"}', {"type": "json", "value": {"color": "blue"}}))
        self.assertFalse(score_answer("oops", {"type": "json", "value": {}}))
        self.assertFalse(score_answer("share now", {"type": "patterns", "required": ["share"], "forbidden": ["now"]}))

    def test_selection(self):
        items, sha = load_suite()
        self.assertEqual(len(sha), 64)
        self.assertEqual(len({x["category"] for x in select_items(items, 4)}), 4)

    def test_regression(self):
        a = {"categories": {"grounding": {"passed": 2, "total": 4}}}
        b = {"categories": {"grounding": {"passed": 1, "total": 4}}}
        self.assertEqual(regressions(a, b), ["grounding"])
