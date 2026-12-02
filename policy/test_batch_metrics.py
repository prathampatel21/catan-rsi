"""Fixed numerical fixtures for batch metrics; no game data or training."""
import math
import unittest

import torch

from policy.batch_metrics import BatchResult, MetricAccumulator, masked_batch


class BatchMetricsTests(unittest.TestCase):
    def test_legal_loss_and_zero_illegal_gradient(self):
        logits = torch.tensor([[2.0, float("nan"), 0.0]], dtype=torch.float64, requires_grad=True)
        result = masked_batch(logits, torch.tensor([[True, False, True]]), torch.tensor([0]))
        self.assertAlmostEqual(result.loss_sum.item(), math.log1p(math.exp(-2.0)), places=12)
        self.assertEqual((result.correct, result.examples), (1, 1))
        result.loss_sum.backward()
        expected = torch.tensor([[-1 / (1 + math.exp(2)), 0.0, 1 / (1 + math.exp(2))]], dtype=torch.float64)
        torch.testing.assert_close(logits.grad, expected, atol=1e-12, rtol=0)

    def test_sample_weighted_aggregation_and_forced_actions(self):
        first = masked_batch(torch.tensor([[0.0, 0.0]]), torch.tensor([[True, True]]), torch.tensor([1]))
        forced = masked_batch(torch.tensor([[1.0, -2.0], [7.0, 1.0], [4.0, 2.0]]),
                              torch.tensor([[True, False], [False, True], [True, False]]),
                              torch.tensor([0, 1, 0]))
        self.assertEqual(forced.loss_sum.item(), 0.0)
        metrics = MetricAccumulator()
        metrics.add(first)
        metrics.add(forced)
        summary = metrics.summary()
        self.assertEqual(summary["examples"], 4)
        self.assertEqual(summary["accuracy"], 0.75)
        self.assertAlmostEqual(summary["loss"], math.log(2) / 4, places=7)

    def test_invalid_masks_targets_and_nonfinite_legal_logits(self):
        logits = torch.tensor([[0.0, 1.0]])
        for mask, targets in ((torch.tensor([[False, False]]), torch.tensor([0])),
                              (torch.tensor([[True, False]]), torch.tensor([1])),
                              (torch.tensor([[True, True]]), torch.tensor([2]))):
            with self.subTest(mask=mask, targets=targets), self.assertRaises(ValueError):
                masked_batch(logits, mask, targets)
        with self.assertRaises(ValueError):
            masked_batch(torch.tensor([[float("inf"), 1.0]]), torch.tensor([[True, True]]), torch.tensor([0]))

    def test_empty_and_invalid_metric_accumulation(self):
        metrics = MetricAccumulator()
        with self.assertRaises(ValueError):
            metrics.summary()
        for result in (BatchResult(torch.tensor(float("nan")), 0, 1),
                       BatchResult(torch.tensor(0.0), 2, 1),
                       BatchResult(torch.tensor(0.0), 0, 0)):
            with self.assertRaises(ValueError):
                metrics.add(result)


if __name__ == "__main__":
    unittest.main()
