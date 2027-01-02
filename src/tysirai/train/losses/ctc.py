"""The CTC loss of the STR models.

It takes its alphabet from the node that decodes the scores (`str.CTCTokenizer`: class 0 is the
blank), so the labels are encoded as the model decodes them.

Built on: torch.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import Any, ClassVar

import torch
from torch.nn import functional as F

from tysirai.core.model import GraphModel
from tysirai.train.losses.base import Loss, LossError, register_loss


def _frames(code: Sequence[Any]) -> int:
    """The frames that a code needs: each repeat of a character needs a blank between."""
    return len(code) + sum(a == b for a, b in pairwise(code))


@register_loss("str.CTC@1", short="ctc")
class CTC(Loss):
    inputs: ClassVar[Mapping[str, str]] = {
        "scores": "the scores of each frame, (B, T, K), with the blank as class 0"
    }
    targets: ClassVar[Mapping[str, str]] = {"target": "the text of the image"}

    def setup(self, model: GraphModel) -> None:
        logits = self.reads["scores"]
        for name, bound in model.graph.nodes.items():
            # built nodes only
            if name in model.executor.keys and logits in bound.inputs.values():
                module = model.executor.node(name)
                characters = getattr(module, "character", None)
                if characters is not None and characters[0] == "[blank]":
                    break
        else:
            raise LossError(f"no CTC decoder (str.CTCTokenizer) reads {logits!r}")
        self.index = {c: i for i, c in enumerate(characters) if i > 0}
        self.cased = any(c != c.lower() for c in self.index)
        self.max_length = getattr(module, "max_length", None)

    def encode(self, text: str) -> list[int]:
        # as DTR: a model without upper case reads lower case; other characters are dropped
        text = text if self.cased else text.lower()
        return [self.index[c] for c in text if c in self.index]

    def lost(self, texts: Sequence[str]) -> int:
        """The targets with a character that is not in the alphabet, which the loss leaves out."""
        return sum(len(self.encode(t)) < len(t) for t in texts)

    def reads_text(self, text: str, frames: int | None = None) -> bool:
        """For `data.filter_targets`: the decoder can read the text (every character in its
        alphabet, at most its `max_length` characters) and the loss can align it to `frames`."""
        text = text if self.cased else text.lower()
        if self.max_length is not None and len(text) > self.max_length:
            return False
        if any(c not in self.index for c in text):
            return False
        return frames is None or _frames(text) <= frames

    def fault(self, name: str, value: Any, shapes: Mapping[str, Sequence[int]]) -> str | None:
        if not isinstance(value, str):
            return "the target is not a text"
        need, given = _frames(self.encode(value)), shapes["scores"][1]
        return None if need <= given else f"it needs {need} frames; the model gives {given}"

    def forward(self, inputs: Mapping[str, torch.Tensor], targets: Mapping[str, Any]) -> Any:
        scores, texts = inputs["scores"], targets["target"]
        codes = [self.encode(t) for t in texts]
        log_probs = scores.float().log_softmax(2).permute(1, 0, 2)  # (T, B, K)
        steps, batch = log_probs.shape[:2]
        for text, code in zip(texts, codes, strict=True):
            if (need := _frames(code)) > steps:  # zero_infinity would hide it
                raise LossError(f"the target {text!r} needs {need} frames; the model gives {steps}")
        flat = torch.tensor([c for code in codes for c in code], dtype=torch.long)
        return F.ctc_loss(
            log_probs,
            flat.to(scores.device),
            input_lengths=torch.full((batch,), steps, dtype=torch.long),
            target_lengths=torch.tensor([len(c) for c in codes], dtype=torch.long),
            blank=0,
            zero_infinity=True,
        )
