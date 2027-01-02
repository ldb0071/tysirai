"""Zero-shot classification with CLIP and SigLIP models of transformers (#1169): the scores against
the library, and an evaluation on a protocol."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("timm")
pytest.importorskip("datasets")
import numpy as np
import transformers as tf
import yaml
from test_multiclass_protocol import protocol
from test_outside_evaluation import IMAGES, _predictions, _run, place
from test_outside_image_text import LIMIT, _images, _make
from test_outside_models import _home, _vit
from typer.testing import CliRunner

import tysirai
from tysirai.cli.main import app
from tysirai.core.model import GraphModel
from tysirai.eval.classes import ClassesError
from tysirai.eval.metrics.multiclass import multiclass_scores, score_multiclass
from tysirai.models.outside import NeedsClassesError, OutsideModelError

__all__ = ["_home", "place"]  # the fixtures

CLASSES = ["red cat", "dog", "the photo"]


def _load(folder: Path, **more: Any) -> GraphModel:
    given = {"task": "classification", "classes": CLASSES, **more}
    return tysirai.load(f"file://{folder}", **given)


def _library(folder: Path, kind: str, texts: list[str]) -> torch.Tensor:
    net = tf.AutoModel.from_pretrained(folder).eval()
    pixels = tf.AutoImageProcessor.from_pretrained(folder)(_images(), return_tensors="pt")
    full = {"padding": "max_length", "max_length": LIMIT}
    padding: dict[str, Any] = full if kind == "siglip" else {"padding": True}
    given = tf.AutoTokenizer.from_pretrained(folder)(texts, return_tensors="pt", **padding)
    with torch.inference_mode():
        return net(**pixels, **given).logits_per_image


@pytest.mark.parametrize("kind", ["clip", "siglip"])
def test_the_scores_are_those_of_the_library(tmp_path: Path, kind: str) -> None:
    folder = _make(tmp_path / kind, kind)
    for templates, texts in ((None, CLASSES), (["a photo of a {}"], None)):
        texts = texts or [f"a photo of a {c}" for c in CLASSES]
        model = _load(folder, templates=templates)
        want = _library(folder, kind, texts)
        out = model(images=_images())
        assert torch.allclose(out["cls:logits"], want, atol=1e-5)
        probs = want.softmax(-1) if kind == "clip" else want.sigmoid()
        assert torch.allclose(out["cls:probs"], probs, atol=1e-6)
        assert torch.equal(out["cls:label"], want.argmax(-1))
    args = model.document.nodes["model"].args  # a part of the graph, so of the run id
    assert (args["classes"], args["templates"]) == (CLASSES, ["a photo of a {}"])


def test_several_templates_give_the_mean_of_their_embeddings(tmp_path: Path) -> None:
    folder = _make(tmp_path / "clip", "clip")
    templates = ["{}", "a photo of the {}"]
    found = _load(folder, templates=templates).executor.node("model").class_embeddings()
    encoder = tysirai.load(f"file://{folder}")
    for i, name in enumerate(CLASSES):
        mean = encoder(texts=[t.replace("{}", name) for t in templates])["texts"].mean(0)
        assert torch.allclose(found[i], mean / mean.norm(), atol=1e-6)


def test_the_model_can_be_trained(tmp_path: Path) -> None:
    model = _load(_make(tmp_path / "clip", "clip"))
    model(images=_images())  # the embeddings are kept, and not used below
    model.train()(images=_images())["cls:logits"].sum().backward()
    net = model.executor.node("model").net
    assert net.text_projection.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("kind", ["clip", "siglip"])
def test_a_saved_model_gives_the_same_scores(tmp_path: Path, kind: str) -> None:
    folder = _make(tmp_path / kind, kind)
    model = _load(folder, templates=["a photo of a {}"])
    want = model(images=_images())["cls:logits"]
    model.save_pretrained(tmp_path / "saved")
    again = GraphModel.from_pretrained(tmp_path / "saved")
    assert torch.equal(again(images=_images())["cls:logits"], want)
    # new weights, new embeddings of the texts
    node = again.executor.node("model")
    state = node.state_dict()
    node.load_state_dict({k: v * (0.5 if "text_model" in k else 1) for k, v in state.items()})
    assert not torch.allclose(again(images=_images())["cls:logits"], want, atol=1e-4)


@pytest.mark.parametrize(
    ("given", "message"),
    [
        ({"classes": None}, "has no classes of its own"),
        ({"classes": ["cat"]}, "needs two or more"),
        ({"classes": "cat"}, "must be a list of texts"),
        ({"classes": ["cat", " "]}, "not empty"),
        ({"templates": []}, "the list is empty"),
        ({"templates": ["a photo"]}, r"needs one \{\}"),
        ({"task": None}, "are for task='classification'"),
    ],
)
def test_wrong_texts_are_refused(tmp_path: Path, given: dict[str, Any], message: str) -> None:
    folder = _make(tmp_path / "clip", "clip")
    with pytest.raises(OutsideModelError, match=message) as caught:
        _load(folder, **given)
    assert isinstance(caught.value, NeedsClassesError) == (
        "classes" in given and not given["classes"]
    )


def test_other_models_take_no_texts(tmp_path: Path, _home: None) -> None:
    with pytest.raises(OutsideModelError, match="of a CLIP or SigLIP model"):
        _load(_vit(tmp_path / "vit"))


def _write(place: Path, classes: list[str], metrics: list[str]) -> None:
    text = yaml.safe_dump(protocol(metrics, {"classes": classes}))
    path = place / "core" / "protocols" / "toy" / "colours-v1.yaml"
    path.write_text(text, encoding="utf-8")


@pytest.mark.parametrize("kind", ["clip", "siglip"])
def test_an_evaluation_from_the_command_line(place: Path, kind: str) -> None:
    _write(place, ["red", "dog", "cat"], ["accuracy", "auroc", "f1_macro"])
    folder = _make(place / kind, kind)
    command = ["evaluate", f"file://{folder}", "--protocol", "toy/colours@v1", "--device", "cpu",
               "--task", "classification", "--json"]  # fmt: skip

    def call(*more: str) -> Any:
        found = CliRunner().invoke(app, [*command, *more])
        assert found.exit_code == 0, found.output
        return json.loads(found.stdout)

    plain = call()  # the names of the protocol are the texts
    run = _run(place, _load(folder, classes=["red", "dog", "cat"]))
    assert run.id == plain["id"]
    images = [
        torch.tensor(c, dtype=torch.uint8).view(3, 1, 1).expand(3, 40, 40) for _, c, _ in IMAGES
    ]
    want = _load(folder, classes=["red", "dog", "cat"])(images=images)["cls:probs"]
    assert torch.allclose(_predictions(run), want, atol=1e-6)
    assert run.record["model"]["classes"].get("independent", False) is (kind == "siglip")

    file = place / "texts.yaml"
    file.write_text("red: the red photo\n", encoding="utf-8")
    more = ["--classes", str(file), "--template", "a {}", "--template", "{}"]
    other = call(*more)
    assert other["id"] != plain["id"] and call(*more)["reused"] is True
    args = {"classes": ["the red photo", "dog", "cat"], "templates": ["a {}", "{}"]}
    given = {"red": 0, "dog": 1, "cat": 2}
    assert _run(place, _load(folder, **args), classes=given).id == other["id"]
    checks = {c["area"]: c for c in call("--check", *more)}
    assert checks["classes"]["status"] == checks["one batch"]["status"] == "ok", checks
    file.write_text("blue: the red photo\n", encoding="utf-8")
    refused = CliRunner().invoke(app, [*command, "--classes", str(file)])
    assert refused.exit_code == 1 and "no class 'blue'" in refused.output


def test_a_sigmoid_has_no_calibration_error(place: Path) -> None:
    _write(place, ["red", "dog", "cat"], ["accuracy", "ece"])
    clip = _load(_make(place / "clip", "clip"), classes=["red", "dog", "cat"])
    assert "ece" in json.dumps(_run(place, clip).metrics)
    siglip = _load(_make(place / "siglip", "siglip"), classes=["red", "dog", "cat"])
    with pytest.raises(ClassesError, match="scores ece, which need probabilities that sum to 1"):
        _run(place, siglip)


def test_the_metrics_that_need_a_distribution() -> None:
    probs, labels = np.array([[0.9, 0.8], [0.3, 0.9]]), np.array([0, 1])
    assert multiclass_scores(probs, labels, ["accuracy", "auroc"])["accuracy"] == 1.0
    for metric in ("ece", "brier"):
        with pytest.raises(ValueError, match="not probabilities"):
            multiclass_scores(probs, labels, [metric])
        with pytest.raises(ValueError, match="not probabilities"):
            score_multiclass(probs.tolist(), [0, 1], k=2, metrics=[metric], primary=metric)
