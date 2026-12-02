"""Deterministic guards for the 1v1 trainer; no model training or game data."""
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from policy.train import assert_finite_training_state, masked_loss


class TrainerGuardTests(unittest.TestCase):
    def test_finite_and_nonfinite_legal_logits(self):
        mask = torch.tensor([[True, False, True]])
        target = torch.tensor([0])
        loss, accuracy = masked_loss(torch.tensor([[1.0, float("nan"), 0.0]]), mask, target)
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertEqual(accuracy.item(), 1.0)
        with self.assertRaises(FloatingPointError):
            masked_loss(torch.tensor([[float("nan"), 0.0, 1.0]]), mask, target)

    def test_illegal_targets_and_empty_masks_fail(self):
        logits = torch.tensor([[0.0, 1.0]])
        for mask, target in ((torch.tensor([[True, False]]), torch.tensor([1])),
                             (torch.tensor([[False, False]]), torch.tensor([0]))):
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                masked_loss(logits, mask, target)

    def test_nonfinite_optimizer_state_fails(self):
        net = nn.Module()
        net.register_parameter("weight", nn.Parameter(torch.tensor([1.0])))
        optimizer = SimpleNamespace(state={"weight": {"mean": torch.tensor([0.0])}})
        assert_finite_training_state(net, optimizer)
        optimizer.state["weight"]["mean"] = torch.tensor([float("inf")])
        with self.assertRaises(FloatingPointError):
            assert_finite_training_state(net, optimizer)


if __name__ == "__main__":
    unittest.main()
