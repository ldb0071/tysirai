"""The losses on classes, on labels and on one number per sample.

Built on: numpy, torch.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
import torch
from torch.nn import functional as F

from tysirai.train.losses.base import Loss, LossError, register_loss


def _number(v: Any) -> float | None:
    """`v` as a number, None when it is something else."""
    if isinstance(v, str) or np.ndim(v) != 0:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


@register_loss("core.CrossEntropy@1", short="cross_entropy")
class CrossEntropy(Loss):
    """`class_weight`: one number per class. The loss then averages over the sum of the weights
    of its samples."""

    inputs: ClassVar[Mapping[str, str]] = {"scores": "the scores of the classes, (B, K)"}
    targets: ClassVar[Mapping[str, str]] = {
        "target": "the class, 0 to K - 1, or a probability for each class"
    }
    metrics = (
        "accuracy",
        "precision",
        "recall",
        "f1",
        "specificity",
        "f1_macro",
        "balanced_accuracy",
    )

    def __init__(
        self, label_smoothing: float = 0.0, class_weight: Sequence[float] | None = None
    ) -> None:
        super().__init__()
        self.label_smoothing, self.class_weight = label_smoothing, class_weight
        if class_weight is not None:
            self.average = "counted"

    def fault(self, name: str, value: Any, shapes: Mapping[str, Sequence[int]]) -> str | None:
        classes = shapes["scores"][-1]
        if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < classes:
            return None
        return f"{self.reads['scores']} has {classes} classes, so the labels are 0 to {classes - 1}"

    def count(self, targets: Mapping[str, Any]) -> float:
        if self.class_weight is None:
            return super().count(targets)
        return math.fsum(self.class_weight[int(y)] for y in targets["target"])

    def forward(self, inputs: Mapping[str, torch.Tensor], targets: Mapping[str, Any]) -> Any:
        scores, weight = inputs["scores"], None
        if self.class_weight is not None:
            weight = torch.tensor(self.class_weight, dtype=torch.float32, device=scores.device)
            scores = scores.float()
        return F.cross_entropy(
            scores,
            torch.as_tensor(targets["target"], device=scores.device),
            weight=weight,
            label_smoothing=self.label_smoothing,
        )


@register_loss("core.BCE@1", short="bce")
class BCE(Loss):
    """The binary cross-entropy averaged over the labels that count. `uncertain` says how the
    label -1 counts: skipped (`ignore`), as a negative (`zeros`) or as a positive (`ones`).
    `class_weight`: the weight of the positives of each class."""

    inputs: ClassVar[Mapping[str, str]] = {"scores": "one logit per class, (B, K)"}
    targets: ClassVar[Mapping[str, str]] = {
        "target": "K labels: 1 positive, 0 negative, -1 uncertain, null or NaN missing (skipped)"
    }
    average = "counted"
    metrics = ("auroc_mean",)

    def __init__(
        self, uncertain: str = "ignore", class_weight: Sequence[float] | None = None
    ) -> None:
        super().__init__()
        self.uncertain, self.class_weight = uncertain, class_weight

    def fault(self, name: str, value: Any, shapes: Mapping[str, Sequence[int]]) -> str | None:
        classes = shapes["scores"][-1]
        if isinstance(value, str) or np.ndim(value) != 1 or len(value) != classes:
            return (
                f"{self.reads['scores']} has {classes} classes, so a sample has a list of as many "
                "labels"
            )
        given = [float("nan") if v is None else _number(v) for v in value]
        if all(v is not None and (v in (0, 1, -1) or math.isnan(v)) for v in given):
            return None
        return "a label is 1, 0, -1 (uncertain) or null (missing)"

    def count(self, targets: Mapping[str, Any]) -> float:
        return int((~torch.isnan(multilabel_targets(targets["target"], self.uncertain))).sum())

    def forward(self, inputs: Mapping[str, torch.Tensor], targets: Mapping[str, Any]) -> Any:
        scores = inputs["scores"]
        t = multilabel_targets(targets["target"], self.uncertain).to(scores.device)
        if scores.shape != t.shape:
            raise LossError(f"bce: scores {tuple(scores.shape)} for targets {tuple(t.shape)}")
        counted = ~torch.isnan(t)
        if not counted.any():  # no label counts in this batch: no gradient, the step goes on
            return scores.sum() * 0.0
        weight = None
        if self.class_weight is not None:
            weight = torch.tensor(self.class_weight, dtype=torch.float32, device=scores.device)
            weight = weight.expand_as(t)[counted]
        return F.binary_cross_entropy_with_logits(
            scores[counted].float(), t[counted], pos_weight=weight
        )


def multilabel_targets(targets: Any, uncertain: str = "ignore") -> torch.Tensor:
    """The targets of `bce` as a float `(B, K)` tensor: 1, 0, and NaN for a label that is
    skipped (missing, or uncertain with `ignore`)."""
    rows = [[float("nan") if v is None else float(v) for v in row] for row in targets]
    if not rows or len({len(r) for r in rows}) != 1:
        raise LossError("bce reads one list of labels per sample, all of one length")
    if wrong := {v for row in rows for v in row if not (v in (0, 1, -1) or math.isnan(v))}:
        raise LossError(f"bce reads the labels 1, 0, -1 and null, got {sorted(wrong)[:5]}")
    t = torch.tensor(rows, dtype=torch.float32)
    if uncertain != "ignore":
        t[t == -1] = 1.0 if uncertain == "ones" else 0.0
    t[t == -1] = float("nan")
    return t


class _Regression(Loss):
    """A loss on one number per sample, such as an age."""

    metrics = ("mae",)
    function: Callable[..., torch.Tensor]

    def fault(self, name: str, value: Any, shapes: Mapping[str, Sequence[int]]) -> str | None:
        found = _number(value)
        fits = found is not None and math.isfinite(found)
        return None if fits else "it is not one finite number"

    def forward(self, inputs: Mapping[str, torch.Tensor], targets: Mapping[str, Any]) -> Any:
        scores = inputs["scores"]
        wanted = torch.as_tensor(targets["target"], dtype=torch.float32, device=scores.device)
        return self.function(values(scores), wanted)


@register_loss("core.L1@1", short="l1")
class L1(_Regression):
    function = staticmethod(F.l1_loss)


@register_loss("core.MSE@1", short="mse")
class MSE(_Regression):
    function = staticmethod(F.mse_loss)


def values(scores: torch.Tensor) -> torch.Tensor:
    """One number per sample, `(B,)`, from scores `(B,)` or `(B, 1)`."""
    if scores.ndim == 2 and scores.shape[1] == 1:
        scores = scores[:, 0]
    if scores.ndim != 1:
        raise LossError(f"l1 and mse read one number per sample, got scores {tuple(scores.shape)}")
    return scores.float()
