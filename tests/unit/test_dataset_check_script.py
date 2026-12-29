"""`scripts/dataset_check.py`: every kind of error in a copy is found, and an equal copy passes."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from PIL import Image

from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.checks import load_checks, mark
from tysirai.hosts.integrity import sha256_file

datasets = pytest.importorskip("datasets")
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "dataset_check.py"
_spec = importlib.util.spec_from_file_location("dataset_check", SCRIPT)
assert _spec is not None and _spec.loader is not None
script = importlib.util.module_from_spec(_spec)
sys.modules["dataset_check"] = script  # its dataclasses look their module up
_spec.loader.exec_module(script)

NAMES = ["red", "blue"]
PIXELS = np.random.default_rng(0).integers(0, 250, (6, 4, 4, 3), np.uint8)
LABELS = [0, 1, 1, 0, 1, 0]


def _read(folder: Path) -> Any:
    split = script.Split({"label": LABELS}, lambda i: {"image": PIXELS[i]})
    return script.Original({"test": split}, {"label": NAMES})


READER = script.Reader((script.File("toy.bin"),), _read)


def _write(tmp_path: Path, pixels: np.ndarray, labels: list[int], size: int = 6) -> None:
    """A catalog with the card of a parquet copy, the copy, and the original file."""
    (tmp_path / "copy").mkdir()
    file = tmp_path / "copy" / "test.parquet"
    features = datasets.Features(
        {"img": datasets.Image(), "label": datasets.ClassLabel(names=NAMES)}
    )
    rows = {"img": [Image.fromarray(p) for p in pixels], "label": labels}
    datasets.Dataset.from_dict(rows, features=features).to_parquet(str(file))
    (tmp_path / "toy.bin").write_bytes(b"toy")
    DatasetCard.parse(
        {
            "name": "lab/Toy", "version": "v1", "title": "Toy", "tasks": ["image-classification"],
            "license": {"name": "unknown", "redistribution": "unstated",
                        "commercial": "unstated", "checked": "2026-12-29"},
            "acquire": {"access": "open", "source": "https://example.org"},
            "governance": {"access": "public", "allowed_uses": ["research"]},
            "samples": {"id": "{split}/{row}", "media": {"image": "image"}},
            "layers": {"label": {"type": "cls.label", "scheme": "one of red, blue"}},
            "splits": {"test": {"size": size}},
            "variants": {"hub": {"format": "parquet", "columns": {"image": "img", "label": "label"},
                                 "splits": {"test": ["test.parquet"]},
                                 "files": {"test.parquet": sha256_file(file)}}},
        }
    ).save(tmp_path / "catalog" / "datasets" / "Toy")  # fmt: skip


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *more: str) -> Path:
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setitem(script.READERS, "lab/Toy", READER)
    monkeypatch.setattr(script, "_commit", lambda: "a" * 40)
    out = tmp_path / "catalog" / "datasets" / "Toy" / "check.yaml"
    folders = ["--originals", str(tmp_path), "--copy", str(tmp_path / "copy")]
    catalog = ["--catalog", str(tmp_path / "catalog"), "--out", str(out)]
    monkeypatch.setattr("sys.argv", ["x", "Toy", "hub", *folders, *catalog, *more])
    script.main()
    return out


def test_an_equal_copy_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(tmp_path, PIXELS, LABELS)
    out = _run(tmp_path, monkeypatch, "--page", str(tmp_path / "page.html"))
    ((card, file),) = load_checks(tmp_path / "catalog").values()
    assert mark(card, file) == "checked by script"
    steps = file.checks[0].steps
    assert steps.count.found == {"test": 6}
    assert steps.loader["image"].compared == steps.labels["label"].compared == 6
    assert "tmp" not in out.read_text(encoding="utf-8")  # no local path
    page = (tmp_path / "page.html").read_text(encoding="utf-8")
    assert page.count("<img") == 6 and "1 blue" in page and str(tmp_path) not in page
    _run(tmp_path, monkeypatch)  # again: the entry is replaced, not repeated
    assert len(yaml.safe_load(out.read_text(encoding="utf-8"))["checks"]) == 1


def _one_pixel(pixels: np.ndarray) -> np.ndarray:
    changed = pixels.copy()
    changed[2, 1, 1, 0] += 5
    return changed


@pytest.mark.parametrize(
    ("pixels", "labels", "size", "step", "count"),
    [
        (_one_pixel(PIXELS), LABELS, 6, "image", 1),
        (PIXELS[..., ::-1], LABELS, 6, "image", 6),  # blue, green, red
        (PIXELS.transpose(0, 2, 1, 3), LABELS, 6, "image", 6),  # turned
        (PIXELS, [0, 1, 1, 0, 1, 1], 6, "label", 1),
        (PIXELS[:5], LABELS[:5], 6, "count", None),
        (PIXELS, LABELS, 7, "count", None),  # the card is wrong, not the copy
    ],
)
def test_each_error_is_found(
    pixels: np.ndarray,
    labels: list[int],
    size: int,
    step: str,
    count: int | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write(tmp_path, pixels, labels, size)
    with pytest.raises(SystemExit, match="give --issue"):
        _run(tmp_path, monkeypatch)
    out = _run(tmp_path, monkeypatch, "--issue", "7")
    steps = yaml.safe_load(out.read_text(encoding="utf-8"))["checks"][0]["steps"]
    steps = {"files": steps["files"], "count": steps["count"], **steps["loader"], **steps["labels"]}
    assert [name for name, s in steps.items() if s["result"] == "failed"] == [step]
    assert steps[step]["issue"] == 7 and (count is None or steps[step]["differ"] == count)
    ((card, file),) = load_checks(tmp_path / "catalog").values()
    assert mark(card, file) == "problem"


def test_another_order_of_the_classes_is_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(tmp_path, PIXELS, LABELS)
    monkeypatch.setitem(globals(), "NAMES", NAMES[::-1])
    with pytest.raises(SystemExit, match="give --issue"):
        _run(tmp_path, monkeypatch)
    assert "label: test: the loader has the classes" in capsys.readouterr().out


def test_a_medium_without_a_reader_is_not_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path, PIXELS, LABELS)
    empty = script.Split({"label": LABELS}, lambda i: {})
    original = script.Original({"test": empty}, {"label": NAMES})
    monkeypatch.setitem(
        globals(), "READER", script.Reader((script.File("toy.bin"),), lambda _: original)
    )
    _run(tmp_path, monkeypatch)
    ((card, file),) = load_checks(tmp_path / "catalog").values()
    assert file.checks[0].steps.loader["image"].note == "No reader yet."
    assert file.checks[0].steps.labels["label"].result == "passed"
    assert mark(card, file) == "not checked"


def test_the_difference_of_two_arrays() -> None:
    a = np.zeros((2, 2), np.uint8)
    assert script.difference(a, a) == 0 and script.difference(a, a + 255) == 255
    assert script.difference(a, a.astype(np.int64)) is None and script.difference(a, a[:1]) is None
