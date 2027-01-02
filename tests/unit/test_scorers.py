"""One scorer per family of metrics, and every protocol of the catalog has one."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tysirai.catalog.cards import Cluster
from tysirai.eval.metrics.card import FAMILIES, in_family
from tysirai.eval.metrics.multiclass import score_multiclass
from tysirai.eval.metrics.multilabel import score_multilabel
from tysirai.eval.protocol import Protocol, load_protocol
from tysirai.eval.scorers import SCORERS, RecordFile, score_records

PROTOCOLS = sorted((Path(__file__).parents[2] / "catalog" / "protocols").rglob("*.yaml"))


def test_every_family_has_a_scorer() -> None:
    assert set(SCORERS) == set(FAMILIES)
    from tysirai.eval.evaluator import _DATASET_RECORDS, _RECORDS

    # and its prediction records are made by one function, per batch or per dataset
    assert set(_RECORDS) | set(_DATASET_RECORDS) == set(FAMILIES)
    assert not set(_RECORDS) & set(_DATASET_RECORDS)


@pytest.mark.parametrize("path", PROTOCOLS, ids=lambda p: p.stem)
def test_the_metrics_of_a_protocol_are_of_its_family(path: Path) -> None:
    protocol = Protocol.load(path)
    assert all(in_family(protocol.family, m) for m in protocol.metrics)


def test_text_records_are_scored_as_by_the_protocol() -> None:
    protocol = load_protocol("str/benchmark@v1")
    entry = protocol.datasets[0]
    records = [
        {"sample_id": "a", "prediction": "Hello", "label": "hello"},
        {"sample_id": "b", "prediction": "wrld", "label": "world"},
    ]
    scores, line = score_records(protocol, entry, records)
    assert scores == protocol.score(entry, ["Hello", "wrld"], ["hello", "world"])
    assert scores.as_dict() == {"n": 2, "word_accuracy": 0.5, "one_minus_ned": 0.9}
    assert line == "word accuracy 50.00 (2)"


def test_number_records_are_scored_as_by_the_protocol() -> None:
    protocol = load_protocol("age/fg-net@v1")
    records = [
        {"sample_id": "a", "prediction": 30.0, "label": 32, "found": True},
        {"sample_id": "b", "prediction": None, "label": 40, "found": True},
        {"sample_id": "c", "prediction": 20.0, "label": 20, "found": False},
    ]
    scores, line = score_records(protocol, protocol.datasets[0], records)
    assert (scores.n, scores.total, scores.get("mae")) == (1, 3, 2.0)
    assert line == "mae 2 (1 of 3 scored)"


def test_the_interval_draws_the_clusters_of_the_card(monkeypatch: pytest.MonkeyPatch) -> None:
    protocol = load_protocol("brain/figshare@v1")
    entry = protocol.datasets[0]
    rng = np.random.default_rng(0)
    right = rng.random(40) < 0.8  # 40 patients of 9 images, each right or wrong as a whole
    records = [
        {
            "sample_id": f"p{p}/{i}.png",
            "prediction": np.eye(3)[(p + (not right[p])) % 3].tolist(),
            "label": p % 3,
        }
        for p in range(40)
        for i in range(9)
    ]
    patient = Cluster(unit="patient", pattern=r"^p(\d+)/")

    def width(**given: object) -> float:
        low, high = score_records(protocol, entry, records, **given)[0].interval  # type: ignore
        return float(high - low)

    single, whole = width(cluster=None), width(cluster=patient)
    assert whole / single == pytest.approx(3, rel=0.3)
    drawn = score_records(protocol, entry, records, cluster=patient)[0].as_dict()
    assert (drawn["resample_unit"], drawn["clusters"]) == ("patient", 40)
    drawn = score_records(protocol, entry, records, cluster=None)[0].as_dict()
    assert drawn["resample_unit"] == "sample" and "clusters" not in drawn
    drawn = score_records(protocol, entry, records[:9], cluster=patient)[0].as_dict()
    assert "resample_unit" not in drawn  # one patient: no interval
    card = SimpleNamespace(card=SimpleNamespace(cluster=patient))
    monkeypatch.setattr("tysirai.catalog.tiers.find_card", lambda ref: card)
    assert width() == whole  # no cluster given: the one of the card
    with pytest.raises(ValueError, match=f"{entry.name}: no patient in the sample id"):
        score_records(protocol, entry, [{**records[0], "sample_id": "x"}], cluster=patient)

    def missing(ref: str) -> None:
        raise LookupError(f"{ref} is in no catalog")

    monkeypatch.setattr("tysirai.catalog.tiers.find_card", missing)
    with pytest.raises(ValueError, match="is in no catalog"):
        width()


@pytest.mark.parametrize("ref", ["brain/figshare@v1", "cxr/nih14@v1"])
def test_the_scores_of_a_file_are_kept_as_arrays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ref: str
) -> None:
    protocol = load_protocol(ref)
    family = protocol.family
    metric: Any = {"multiclass": score_multiclass, "multilabel": score_multilabel}[family]
    monkeypatch.setitem(metric.__kwdefaults__, "resamples", 20)
    k = len((protocol.multiclass or protocol.multilabel).classes)  # type: ignore[union-attr]
    rng = np.random.default_rng(0)
    given: list[list[float] | None] = rng.dirichlet(np.ones(k), 30).tolist()
    given[3], given[4] = None, [float("nan")] * k  # both are missing answers
    single = family == "multiclass"
    labels = (rng.integers(0, k, 30) if single else rng.integers(0, 2, (30, k))).tolist()
    want = getattr(protocol, f"score_{family}")(given, labels)

    file = tmp_path / "p.jsonl"
    rows = zip(given, labels, strict=True)
    lines = [json.dumps({"sample_id": str(i), "prediction": p, "label": y})
             for i, (p, y) in enumerate(rows)]  # fmt: skip
    file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    kinds, score = set(), getattr(Protocol, f"score_{family}")

    def seen(self: Protocol, predictions: list[object], *rest: object) -> object:
        kinds.update(type(p) for p in predictions)
        return score(self, predictions, *rest)

    monkeypatch.setattr(Protocol, f"score_{family}", seen)
    found = score_records(protocol, protocol.datasets[0], RecordFile(file), cluster=None)[0]
    assert kinds == {np.ndarray, type(None)}  # no list of numbers, which takes four times as much
    assert found.scores == want
