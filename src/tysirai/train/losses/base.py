"""The form of a loss: a `torch.nn.Module` with a name and a version, and what it declares.

A change of the formula is a new version, as for a node. The trainer reads from the class which
outputs and targets the loss takes, how it averages, and which targets fit it.

Built on: torch.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar, Literal

import torch
from torch import nn

from tysirai.core.model import GraphModel
from tysirai.core.versions import parse_type_name

__all__ = ["LOSSES", "Loss", "LossError", "find_loss", "make_loss", "register_loss"]


class LossError(ValueError):
    """The loss does not exist, or it does not fit its settings, the model or the data."""


class Loss(nn.Module):
    """A loss of a recipe. The arguments of `__init__` are its settings."""

    name: ClassVar[str] = ""
    """The registered name with its version, set by `register_loss`."""
    inputs: ClassVar[Mapping[str, str]] = {"scores": "one number per sample"}
    """What `forward` reads from the model: each name with its meaning."""
    targets: ClassVar[Mapping[str, str]] = {"target": "one number per sample"}
    """What `forward` reads from the rows: each name with its meaning."""
    average: Literal["sample", "counted", "batch"] = "sample"
    """What the loss averages over: the samples, what `count` counts, or the whole batch. A loss
    with the average `batch` is not the mean of its parts, so its batch cannot be split."""
    metrics: ClassVar[Sequence[str]] = ()
    """The metrics of a validation that fit the loss, by the names of their cards."""
    reads: Mapping[str, str] = {}
    """The graph output (`node:port`) of each input, set by `make_loss`."""

    def setup(self, model: GraphModel) -> None:
        """Look at the model once, before the training."""

    def fault(self, name: str, value: Any, shapes: Mapping[str, Sequence[int]]) -> str | None:
        """Why `value` does not fit as the target `name` of one sample, or None when it does.
        `shapes` has the shape of each input for a batch."""
        return None

    def count(self, targets: Mapping[str, Any]) -> float:
        """What the loss of this batch averages over. The trainer weights each part of a split
        step by it, so the step gives the mean over the whole step, however it is split."""
        return len(next(iter(targets.values())))

    def forward(self, inputs: Mapping[str, torch.Tensor], targets: Mapping[str, Any]) -> Any:
        """The mean loss of the batch."""
        raise NotImplementedError


LOSSES: dict[str, type[Loss]] = {}
"""The registered losses, by name with version and by short name."""


def register_loss(name: str, *, short: str | None = None) -> Callable[[type[Loss]], type[Loss]]:
    """Class decorator: register a loss as `name`, such as `seg.Dice@1`. A `short` name always
    means this version."""
    if parse_type_name(name).version is None:
        raise LossError(f"{name!r}: a registered loss needs a version, e.g. @1")

    def decorator(cls: type[Loss]) -> type[Loss]:
        if not (isinstance(cls, type) and issubclass(cls, Loss)):
            raise LossError(f"{name}: {cls!r} is not a subclass of Loss")
        names = [name] if short is None else [name, short]
        for key in names:
            if LOSSES.get(key, cls) is not cls:
                raise LossError(
                    f"{key} is already registered; a released version is frozen, register a new "
                    "version instead"
                )
        cls.name = name
        LOSSES.update(dict.fromkeys(names, cls))
        return cls

    return decorator


def find_loss(kind: str) -> type[Loss]:
    """The class of a loss, by its name with version or its short name."""
    if kind not in LOSSES:
        raise LossError(f"unknown loss {kind!r}; TysirAI has {sorted(LOSSES)}")
    return LOSSES[kind]


def make_loss(
    kind: str, model: GraphModel | None, inputs: Mapping[str, str], **settings: Any
) -> Loss:
    """The loss `kind` with its settings, for the graph outputs `inputs` (name to `node:port`)."""
    cls = find_loss(kind)
    if set(inputs) != set(cls.inputs):
        raise LossError(f"{kind} reads the inputs {sorted(cls.inputs)}, got {sorted(inputs)}")
    try:
        loss = cls(**settings)
    except TypeError as exc:  # an unknown setting
        raise LossError(f"loss {kind}: {exc}") from exc
    loss.reads = dict(inputs)
    if model is not None:
        loss.setup(model)
    return loss
