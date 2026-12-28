import unittest
from bloom.review_policy import assess
from bloom.review_candidate import newest


def metrics(all_loss, source_loss):
    return {"_all": {"loss": all_loss, "tokens": 20}, "text": {"loss": source_loss, "tokens": 20}}


class ReviewTests(unittest.TestCase):
    def test_improvement(self):
        self.assertEqual(assess(metrics(2, 2), metrics(1.9, 1.9))["recommendation"], "eligible_for_review")

    def test_regression(self):
        self.assertEqual(assess(metrics(2, 2), metrics(1.9, 2.2))["recommendation"], "needs_review")

    def test_invalid(self):
        with self.assertRaises(ValueError):
            assess(metrics(2, 2), metrics(float("nan"), 1))
        with self.assertRaises(ValueError):
            assess(metrics(2, 2), {"_all": {"loss": 1, "tokens": 20}})

    def test_newest_numeric(self):
        self.assertEqual(newest(["training/session-9/checkpoints/step-0000010/state.json",
                                 "training/session-10/checkpoints/step-0000020/state.json"])[:2], (10, 20))
