"""Deterministic masked-loss unit tests; these fixtures are not game data.

Run with PYTHONHASHSEED=0 python -m unittest policy.test_masked_loss_math.
This file does not implement or run a training procedure.
"""
import math
import unittest

import torch
import torch.nn.functional as F


def checked_loss(logits, mask, labels):
    """Reference loss for testing legality and numerical behavior."""
    if logits.ndim != 2 or mask.shape != logits.shape or mask.dtype != torch.bool:
        raise ValueError("logits and Boolean mask must have the same 2-D shape")
    if labels.dtype != torch.long or labels.shape != (logits.shape[0],):
        raise ValueError("labels must be one integer action per row")
    if not mask.any(dim=1).all() or (labels < 0).any() or (labels >= logits.shape[1]).any():
        raise ValueError("each row needs a legal, in-range action")
    if not mask.gather(1, labels[:, None]).all() or not torch.isfinite(logits[mask]).all():
        raise ValueError("target must be legal and legal logits finite")
    return F.cross_entropy(logits.masked_fill(~mask, -torch.inf), labels)


class MaskedLossMathTests(unittest.TestCase):
    def test_normalization_and_zero_illegal_gradient(self):
        logits = torch.tensor([[2.0, 20.0, 0.0]], dtype=torch.float64, requires_grad=True)
        mask = torch.tensor([[True, False, True]])
        labels = torch.tensor([0], dtype=torch.long)
        loss = checked_loss(logits, mask, labels)
        self.assertAlmostEqual(loss.item(), math.log1p(math.exp(-2.0)), places=12)
        loss.backward()
        expected = torch.tensor([[-1 / (1 + math.exp(2)), 0.0, 1 / (1 + math.exp(2))]], dtype=torch.float64)
        torch.testing.assert_close(logits.grad, expected, atol=1e-12, rtol=0)

    def test_forced_action_has_zero_loss_and_gradient(self):
        logits = torch.tensor([[4.0, -3.0, 9.0]], requires_grad=True)
        loss = checked_loss(logits, torch.tensor([[False, True, False]]), torch.tensor([1]))
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        torch.testing.assert_close(logits.grad, torch.zeros_like(logits), atol=0, rtol=0)

    def test_invalid_masks_targets_and_nonfinite_logits_fail(self):
        logits = torch.tensor([[0.0, 1.0]])
        for mask, labels in ((torch.tensor([[False, False]]), torch.tensor([0])),
                             (torch.tensor([[True, False]]), torch.tensor([1])),
                             (torch.tensor([[True, True]]), torch.tensor([2]))):
            with self.assertRaises(ValueError):
                checked_loss(logits, mask, labels)
        with self.assertRaises(ValueError):
            checked_loss(torch.tensor([[float('nan'), 1.0]]), torch.tensor([[True, True]]), torch.tensor([0]))


if __name__ == "__main__":
    unittest.main()
