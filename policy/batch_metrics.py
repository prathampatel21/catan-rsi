"""Masked cross-entropy and sample-weighted classification metrics.

This module is an independent numerical component, not a training loop. It
accepts already-produced logits and does not create a model or a dataset.
"""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class BatchResult:
    loss_sum: torch.Tensor
    correct: int
    examples: int


def masked_batch(logits, legal_mask, targets):
    """Compute differentiable summed cross-entropy and legal top-1 counts."""
    if not all(isinstance(x, torch.Tensor) for x in (logits, legal_mask, targets)):
        raise TypeError("logits, mask and targets must be tensors")
    if logits.ndim != 2 or not logits.is_floating_point() or not logits.numel():
        raise ValueError("logits must be nonempty floating [batch, actions]")
    if legal_mask.shape != logits.shape or legal_mask.dtype != torch.bool:
        raise ValueError("legal_mask must be Boolean and match logits")
    if targets.shape != (logits.shape[0],) or targets.dtype != torch.long:
        raise ValueError("targets must be int64 [batch]")
    if legal_mask.device != logits.device or targets.device != logits.device:
        raise ValueError("all tensors must share a device")
    if not bool(legal_mask.any(dim=1).all()):
        raise ValueError("every example needs at least one legal action")
    if bool((targets < 0).any()) or bool((targets >= logits.shape[1]).any()):
        raise ValueError("target index outside action space")
    if not bool(legal_mask.gather(1, targets[:, None]).all()):
        raise ValueError("target action is illegal")
    if not bool(torch.isfinite(logits[legal_mask]).all()):
        raise ValueError("legal logits must be finite")
    masked = logits.masked_fill(~legal_mask, -torch.inf)
    loss_sum = F.cross_entropy(masked, targets, reduction="sum")
    correct = int((masked.argmax(dim=1) == targets).sum().item())
    return BatchResult(loss_sum, correct, logits.shape[0])


class MetricAccumulator:
    """Accumulate example-weighted loss and accuracy across evaluated batches."""
    def __init__(self):
        self.loss_sum = 0.0
        self.correct = 0
        self.examples = 0

    def add(self, result):
        if not isinstance(result, BatchResult) or type(result.examples) is not int or result.examples <= 0:
            raise ValueError("result must be a nonempty BatchResult")
        if type(result.correct) is not int or not 0 <= result.correct <= result.examples:
            raise ValueError("correct count is outside the batch")
        if not isinstance(result.loss_sum, torch.Tensor) or result.loss_sum.ndim != 0:
            raise ValueError("loss_sum must be a scalar tensor")
        loss = float(result.loss_sum.detach().cpu().item())
        if not math.isfinite(loss) or loss < 0:
            raise ValueError("loss_sum must be finite and nonnegative")
        self.loss_sum += loss
        self.correct += result.correct
        self.examples += result.examples

    def summary(self):
        if not self.examples:
            raise ValueError("no examples accumulated")
        return {"loss": self.loss_sum / self.examples, "accuracy": self.correct / self.examples,
                "examples": self.examples}
