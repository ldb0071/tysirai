"""The losses of a recipe: registered classes with a name and a version, as nodes are.

| In a recipe | Registered name | Reads |
|---|---|---|
| `ctc` | `str.CTC@1` | the frames of an STR model with a CTC decoder, and a text |
| `cross_entropy` | `core.CrossEntropy@1` | the scores of the classes, and a class |
| `l1`, `mse` | `core.L1@1`, `core.MSE@1` | one number per sample (an age, for example) |
| `bce` | `core.BCE@1` | one logit per label, and several labels per sample (multi-label) |

A short name always means this version.

Built on: numpy, torch.
"""

from tysirai.train.losses.base import (
    LOSSES,
    Loss,
    LossError,
    find_loss,
    make_loss,
    register_loss,
)
from tysirai.train.losses.core import BCE, L1, MSE, CrossEntropy, multilabel_targets, values
from tysirai.train.losses.ctc import CTC

__all__ = [
    "BCE",
    "CTC",
    "L1",
    "LOSSES",
    "MSE",
    "CrossEntropy",
    "Loss",
    "LossError",
    "find_loss",
    "make_loss",
    "multilabel_targets",
    "register_loss",
    "values",
]
