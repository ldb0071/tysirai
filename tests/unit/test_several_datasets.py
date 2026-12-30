"""`load_dataset` with several datasets, and with random parts."""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Any

import pytest
import yaml
from test_listed_cards import catalog, photos, sha, write  # noqa: F401  (fixtures)

from tysirai import service
from tysirai.catalog.listed import file_code
from tysirai.data.loaders import DataNotFoundError, load_dataset

TOY, NAMED = "lab/Toy@v2", "lab/Named@v1"


@pytest.fixture
def named(photos: Path, tmp_path: Path) -> Path:  # noqa: F811
    """A second dataset, whose names have words: `7_MarieCurié_30_f.png`, four per person."""
    rows = ["size\tcode"]
    source = next((tmp_path / "data").rglob("*_x0*")).read_bytes()
    for n in range(40):
        path = f"images/{n}_Per_{n // 4}é_{20 + n}_{'mf'[n % 2]}.png"
        write(tmp_path / "named" / path, source)
        rows.append(f"{len(source)}\t{file_code(path, sha(source))}")
    folder = photos / "Named"
    listed = write(folder / "manifests/release.tsv.gz", gzip.compress("\n".join(rows).encode()))
    place = {"path": "images/{n}_{identity}_{age}_{gender}.png", "field": "image"}
    entry = place | {"labels": "in the name"}
    tree = write(folder / "files.yaml", {"files": "files/1", "card": NAMED, "tree": [entry]})
    card = yaml.safe_load((photos / "Toy/card.yaml").read_text(encoding="utf-8"))
    pattern = r"[0-9]+_(.+)_[0-9]+_[mf]\.png$"
    card |= {
        "name": "lab/Named",
        "version": "v1",
        "samples": card["samples"] | {"cluster": {"unit": "subject", "pattern": pattern}},
        "layers": {
            "age": card["layers"]["age"],
            "gender": card["layers"]["gender"] | {"values": {"m": "a", "f": "b"}},
            "identity": {"type": "face.identity", "scheme": "name"},
        },
        "splits": {"all": {"size": 40}},
        "sha256": {"files.yaml": tree, "manifests/release.tsv.gz": listed},
    }
    write(folder / "card.yaml", card)
    (copy,) = service.data_scan([tmp_path / "named"])["copies"]
    assert copy["splits_ok"] == ["all"]
    return folder


def test_labels_with_words_in_a_file_name(named: Path) -> None:
    row = load_dataset(NAMED, "all")
    first = {r["sample_id"]: r for r in row}["images/5_Per_1é_25_f.png"]
    assert (first["identity"], first["age"], first["gender"]) == ("Per_1é", 25, "b")


def test_several_datasets_as_one_table(named: Path) -> None:
    data = load_dataset([TOY, NAMED], "all", needs=["age"])
    assert data.column_names == ["sample_id", "age", "dataset"]
    assert data["dataset"][:] == [TOY] * 6 + [NAMED] * 40
    shared = load_dataset([TOY, NAMED], "all")
    assert shared.column_names == ["sample_id", "image", "age", "gender", "dataset"]
    assert shared[0]["image"].mode == shared[45]["image"].mode == "RGB"
    with pytest.raises(DataNotFoundError, match=r"lab/Toy@v2.*identity"):
        load_dataset([TOY, NAMED], "all", needs=["identity"])
    with pytest.raises(ValueError, match="twice"):
        load_dataset([TOY, "lab/Toy"], "all")
    with pytest.raises(ValueError, match="not protocols"):
        load_dataset([TOY, "lab/Toy/age@v1"], "all")


def test_another_label_with_the_same_name(named: Path, tmp_path: Path) -> None:
    card: dict[str, Any] = yaml.safe_load((named / "card.yaml").read_text(encoding="utf-8"))
    card["layers"]["age"]["type"] = "age.apparent"
    write(named / "card.yaml", card)
    service.data_scan([tmp_path / "named"])
    with pytest.raises(ValueError, match=r"not the same label.*age\.apparent"):
        load_dataset([TOY, NAMED], "all", needs=["age"])


def test_random_parts(named: Path) -> None:
    shares = {"train": 0.5, "test": 0.5}
    both = load_dataset([TOY, NAMED], "all", needs=["age"], parts=shares, seed=1)
    assert [*both] == ["train", "test"] and sum(map(len, both.values())) == 46
    alone = load_dataset(NAMED, "all", parts=shares, seed=1)
    people = [set(alone[part]["identity"]) for part in shares]
    assert people[0] and people[1] and not people[0] & people[1]  # a person is in one part
    for part, table in both.items():  # the other dataset changes nothing
        ids = [i for i, n in zip(table["sample_id"], table["dataset"], strict=True) if n == NAMED]
        assert ids == alone[part]["sample_id"][:]
        # the same samples as the text of the split, which a recipe and the leak check read
        text = f"all?parts=train:0.5,test:0.5&seed=1&part={part}"
        assert load_dataset(NAMED, text)["sample_id"][:] == ids
    other = load_dataset(NAMED, "all", parts=shares, seed=2)
    assert other["test"]["sample_id"][:] != alone["test"]["sample_id"][:]
    with pytest.raises(ValueError, match="share"):
        load_dataset(NAMED, "all", parts={})
