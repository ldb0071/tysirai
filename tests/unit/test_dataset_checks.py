"""The record of a dataset check, `check.yaml`, and the mark that follows from it (#1012)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.checks import CheckFile, load_checks, mark, variant_hash

SHA = "a" * 64


def _card(tmp_path: Path, **changes: Any) -> DatasetCard:
    def variant(name: str) -> dict[str, Any]:
        return {
            "format": "parquet",
            "columns": {"image": "img", "class": "label"},
            "splits": {"train": [f"{name}-train.parquet"], "test": [f"{name}-test.parquet"]},
            "files": {f"{name}-train.parquet": SHA, f"{name}-test.parquet": "b" * 64},
        }

    data: dict[str, Any] = {
        "name": "lab/Toy",
        "version": "v1",
        "title": "Toy",
        "tasks": ["toy/classes"],
        "license": {"name": "MIT", "redistribution": "allowed", "commercial": "allowed",
                    "checked": "2026-12-29"},
        "acquire": {"access": "open", "source": "https://example.org"},
        "governance": {"access": "public", "allowed_uses": ["research"]},
        "samples": {"id": "{split}/{row}", "media": {"image": "image"}},
        "layers": {"class": {"type": "cls.label", "scheme": "2 classes"}},
        "splits": {"train": {"size": 150_000}, "test": {"size": 200}},
        "variants": {"hub": variant("hub"), "release": variant("release")},
        **changes,
    }  # fmt: skip
    card = DatasetCard.parse(data)
    card.save(tmp_path / "datasets" / "Toy")
    return card


def _check(card: DatasetCard, name: str) -> dict[str, Any]:
    return {
        "variant": name,
        "files_sha256": variant_hash(card.variants[name]),
        "date": "2026-12-30",
        "tysirai": "0.1.9",
        "commit": "c" * 40,
        "compared_with": "original",
        "originals": [{"name": "toy.tar.gz", "url": "https://example.org/toy.tar.gz",
                       "bytes": 10, "sha256": SHA}],
        "steps": {
            "files": {"result": "passed"},
            "count": {"result": "passed", "found": {"train": 150_000, "test": 200}},
            "loader": {"image": {"result": "passed", "compared": 10_200, "seed": 0}},
            "labels": {"class": {"result": "passed", "compared": 150_200}},
            "by_eye": {"result": "not_run"},
        },
    }  # fmt: skip


def _file(card: DatasetCard) -> dict[str, Any]:
    checks = [_check(card, name) for name in ("hub", "release")]
    return {"check": "check/1", "card": "lab/Toy@v1", "checks": checks}


def _load(tmp_path: Path, data: dict[str, Any]) -> tuple[DatasetCard, CheckFile]:
    (tmp_path / "datasets" / "Toy" / "check.yaml").write_text(yaml.safe_dump(data), "utf-8")
    (found,) = load_checks(tmp_path).values()
    return found


def _set(data: dict[str, Any], path: str, value: Any) -> None:
    *keys, last = path.split(".")
    for key in keys:
        data = data[int(key)] if key.isdigit() else data[key]
    data[last] = value


def test_the_mark_follows_from_the_steps(tmp_path: Path) -> None:
    card = _card(tmp_path)
    data = _file(card)
    assert mark(card, None) == "not checked"
    assert mark(*_load(tmp_path, data)) == "checked by script"
    seen = {"result": "passed", "date": "2026-12-30", "samples": 20, "seed": 0}
    data["checks"][0]["steps"]["by_eye"] = seen
    assert mark(*_load(tmp_path, data)) == "checked by script"  # the lowest of the variants
    data["checks"][1]["steps"]["by_eye"] = seen
    assert mark(*_load(tmp_path, data)) == "checked by a person"
    one = copy.deepcopy(data)
    del one["checks"][1]
    assert mark(*_load(tmp_path, one)) == "not checked"
    _set(data, "checks.1.steps.labels.class", {"result": "not_run"})
    assert mark(*_load(tmp_path, data)) == "not checked"
    failed = {"result": "failed", "issue": 7, "compared": 150_200, "differ": 3}
    _set(data, "checks.0.steps.labels.class", failed)
    assert mark(*_load(tmp_path, data)) == "problem"


def test_a_check_of_other_files_is_out_of_date(tmp_path: Path) -> None:
    card = _card(tmp_path)
    data = _file(card)
    noted = _card(tmp_path, notes=["A new note."])
    assert mark(*_load(tmp_path, data)) == "checked by script" and noted.notes
    variants = card.model_dump(mode="json")["variants"]
    variants["hub"]["files"]["hub-test.parquet"] = "d" * 64
    _card(tmp_path, variants=variants)
    assert mark(*_load(tmp_path, data)) == "not checked"


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        ("card", "lab/Toy@v2", "the card is lab/Toy@v1"),
        ("checks.0.variant", "release", "given twice"),
        ("checks.0.variant", "other", "no such variant"),
        ("checks.0.compared_with", "copy", "says what was used"),
        ("checks.0.originals", [], "originals"),
        ("checks.0.originals.0.name", "D:/data/toy.tar.gz", "a local path"),
        ("checks.0.originals.0.name", "/data/toy.tar.gz", "a local path"),
        ("checks.0.originals.0.url", "https://me:secret@example.org/a", "without a user"),
        ("checks.0.steps.files", {"result": "failed"}, "names its `issue`"),
        ("checks.0.steps.files", {"result": "passed", "issue": 3}, "only a failed one"),
        ("checks.0.steps.count.found", {"train": 150_000}, "the card has"),
        ("checks.0.steps.labels.class.compared", 150_000, "expected 150200 to 150200"),
        ("checks.0.steps.labels.class.differ", 1, "none differs"),
        ("checks.0.steps.loader.image.compared", 9_000, "expected 10200 to 150200"),
        ("checks.0.steps.loader.image.seed", None, "`seed` is missing"),
        ("checks.0.steps.loader", {}, r"one line for each of \['image'\]"),
        ("checks.0.steps.labels.other", {"result": "not_run"}, "one line for each"),
        ("checks.0.steps.by_eye", {"result": "passed"}, "by_eye"),
        ("checks.0.mark", "checked by a person", "Extra inputs"),
    ],
)
def test_a_wrong_file_is_refused(tmp_path: Path, path: str, value: Any, match: str) -> None:
    data = _file(_card(tmp_path))
    _set(data, path, value)
    with pytest.raises(ValueError, match=match):
        _load(tmp_path, data)


def test_each_sensor_has_its_line_and_one_that_was_not_checked_counts(tmp_path: Path) -> None:
    media = {"front": "image", "back": "image", "lidar": "point-cloud"}
    fields = {"x": "m", "y": "m", "z": "m"}
    arrays = {"lidar": {"shape": [None, 3], "stored": "float32", "fields": fields}}
    variant = {
        "format": "parquet",
        "columns": {"front": "f", "lidar": "l", "class": "label"},
        "without": ["back"],
        "splits": {"test": ["test.parquet"]},
        "files": {"test.parquet": SHA},
    }
    card = _card(
        tmp_path,
        samples={"id": "{split}/{row}", "media": media, "arrays": arrays},
        splits={"test": {"size": 200}},
        variants={"hub": variant},
    )
    passed = {"result": "passed", "compared": 200}
    check = _check(card, "hub")
    check["steps"] |= {
        "count": {"result": "passed", "found": {"test": 200}},
        "loader": {"front": passed, "lidar": passed},
        "labels": {"class": passed},
    }
    data = {"check": "check/1", "card": "lab/Toy@v1", "checks": [check]}
    with pytest.raises(ValueError, match="`same_moment` is missing"):
        _load(tmp_path, data)
    check["steps"]["same_moment"] = passed
    assert mark(*_load(tmp_path, data)) == "checked by script"
    check["steps"]["loader"]["lidar"] = {"result": "not_run", "note": "No reader yet."}
    assert mark(*_load(tmp_path, data)) == "not checked"
