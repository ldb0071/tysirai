"""The registered losses: their names, what they declare, and how they refuse."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from tysirai.train.losses import (
    BCE,
    CTC,
    LOSSES,
    MSE,
    CrossEntropy,
    Loss,
    LossError,
    find_loss,
    make_loss,
    register_loss,
)

SHORT = {
    "ctc": "str.CTC@1",
    "cross_entropy": "core.CrossEntropy@1",
    "l1": "core.L1@1",
    "mse": "core.MSE@1",
    "bce": "core.BCE@1",
}


@pytest.mark.parametrize(("short", "name"), SHORT.items())
def test_a_short_name_means_version_1(short: str, name: str) -> None:
    assert find_loss(short) is find_loss(name) and find_loss(short).name == name


def test_a_released_version_is_frozen(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(LOSSES):  # what the test registers is taken out again
        monkeypatch.setitem(LOSSES, key, LOSSES[key])
    with pytest.raises(LossError, match="needs a version"):
        register_loss("toy.Loss")
    with pytest.raises(LossError, match="not a subclass of Loss"):
        register_loss("toy.Loss@1")(torch.nn.Module)  # type: ignore[arg-type]
    for name, short in (("core.MSE@1", None), ("toy.Other@1", "mse")):
        with pytest.raises(LossError, match="already registered"):
            register_loss(name, short=short)(type("Other", (Loss,), {}))
    assert "toy.Other@1" not in LOSSES
    register_loss("core.MSE@1", short="mse")(MSE)  # the same class again, as in a reload


def test_an_unknown_loss_setting_or_input_is_an_error() -> None:
    with pytest.raises(LossError, match=r"unknown loss 'dice'.*'mse'"):
        make_loss("dice", None, {"scores": "x:y"})
    with pytest.raises(LossError, match=r"loss mse: .*label_smoothing"):
        make_loss("mse", None, {"scores": "x:y"}, label_smoothing=0.1)
    with pytest.raises(LossError, match=r"reads the inputs \['scores'\], got \['logits'\]"):
        make_loss("mse", None, {"logits": "x:y"})


@pytest.mark.parametrize(
    ("kind", "settings", "targets"),
    [
        ("cross_entropy", {}, [0, 2, 1, 1]),
        ("cross_entropy", {"class_weight": [1.0, 2.0, 0.3]}, [0, 2, 1, 1]),
        ("bce", {}, [[1, 0, -1], [None, 1, 0], [None, -1, None], [1, 1, 1]]),
        ("bce", {"uncertain": "ones", "class_weight": [1.0, 2.0, 0.3]}, [[1, 0, -1]] * 4),
        ("mse", {}, [1.0, 2.0, 3.0, 4.0]),
    ],
)
def test_the_parts_weighted_by_their_count_give_the_whole(
    kind: str, settings: dict[str, Any], targets: list[Any]
) -> None:
    scores = torch.randn(4, 1 if kind == "mse" else 3, generator=torch.Generator().manual_seed(0))
    loss = make_loss(kind, None, {"scores": "x:y"}, **settings)
    parts = [(scores[i : i + 1], {"target": targets[i : i + 1]}) for i in range(4)]
    total = sum(loss.count(t) * loss({"scores": s}, t) for s, t in parts)
    whole = {"target": targets}
    assert torch.allclose(loss({"scores": scores}, whole), total / loss.count(whole))


def test_what_a_loss_averages_over_follows_its_settings() -> None:
    at = {"scores": "x:y"}
    assert make_loss("cross_entropy", None, at).average == "sample"
    assert make_loss("cross_entropy", None, at, class_weight=[1.0, 2.0]).average == "counted"
    assert CrossEntropy.average == "sample" and BCE.average == "counted"
    assert CTC.average == "sample"
