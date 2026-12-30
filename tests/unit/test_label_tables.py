"""Labels in CSV files, and a second image of a sample."""

from __future__ import annotations

import gzip
import io
from pathlib import Path
from typing import Any

import pytest
import yaml
from test_listed_cards import catalog, sha, write  # noqa: F401  (fixture)

from tysirai import service
from tysirai.catalog.cards import CardError, DatasetCard
from tysirai.catalog.listed import TreeEntry
from tysirai.data.loaders import DataNotFoundError, load_dataset

NAME = "lab/Tables@v1"
MEAN = "file,real,mean,sex\n1.png,20,21.5,m\n2.png,30,29,\n"
VOTES = "file,vote,who\n1.png,20,33\n2.png,29,-1\n1.png,23,\n"
TREE: list[dict[str, Any]] = [
    {"path": "{split}/{n}.png", "field": "image"},
    {"path": "{split}/{n}.png_face.png", "field": "image_face", "read": "file"},
    {
        "path": "mean_{split}.csv",
        "table": {
            "of": "{split}/{file}",
            "columns": {"age": "real", "apparent": "mean", "gender": "sex"},
        },
    },
    {
        "path": "votes_{split}.csv",
        "table": {
            "of": "{split}/{file}",
            "rows": "many",
            "missing": ["-1"],
            "columns": {"votes": "vote", "voter_age": "who"},
        },
    },
]


def build(folder: Path, root: Path, base: dict[str, Any], **change: Any) -> None:
    """The card and the data: splits `train` and `test` with two images each."""
    image = pytest.importorskip("PIL.Image")
    files: dict[str, tuple[str, bytes]] = {}
    for split in ("train", "test"):
        for n in (1, 2):
            for name, size in ((f"{n}.png", 8), (f"{n}.png_face.png", 4)):
                buffer = io.BytesIO()
                image.new("RGB", (size, size), (n, n, len(split))).save(buffer, "PNG")
                files[f"{split}/{name}"] = ("" if "face" in name else split, buffer.getvalue())
        files[f"mean_{split}.csv"] = ("", change.get("mean", MEAN).encode())
        files[f"votes_{split}.csv"] = ("", VOTES.encode())
    rows = ["split\tpath\tsize\tsha256"]
    for path, (split, data) in files.items():
        write(root / path, data)
        rows.append(f"{split}\t{path}\t{len(data)}\t{sha(data)}")
    listed = write(folder / "manifests/release.tsv.gz", gzip.compress("\n".join(rows).encode()))
    tree = write(
        folder / "files.yaml", {"files": "files/1", "card": NAME, "tree": change.get("tree", TREE)}
    )
    number = {"scheme": "years", "range": [0, 100]}
    layers = {
        "age": {"type": "age.real"} | number,
        "apparent": {"type": "age.apparent"} | number,
        "gender": {"type": "face.gender", "scheme": "s", "values": {"m": "male", "f": "female"}},
        "votes": {"type": "age.votes"} | number,
        "voter_age": {"type": "age.voter_age"} | number,
    }
    card = base | {
        "name": "lab/Tables",
        "version": "v1",
        "samples": {"id": "{path}", "media": {"image": "image", "image_face": "image"}},
        "layers": layers,
        "splits": {"train": {"size": 2}, "test": {"size": 2}},
        "files": {
            "format": "image-folder", "list": "manifests/release.tsv.gz", "names": "readable",
        },
        "sha256": {"files.yaml": tree, "manifests/release.tsv.gz": listed},
    }  # fmt: skip
    write(folder / "card.yaml", card)


@pytest.fixture
def where(catalog: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:  # noqa: F811
    pytest.importorskip("datasets")
    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "cache"))
    base = yaml.safe_load((catalog / "Toy/card.yaml").read_text(encoding="utf-8"))
    return catalog / "Tables", tmp_path / "tables", base


def test_labels_and_lists_from_tables(where: Any) -> None:
    build(*where)
    (copy,) = service.data_scan([where[1]])["copies"]
    assert sorted(copy["splits_ok"]) == ["test", "train"] and copy["extra"] == []
    one, two = load_dataset(NAME, "test")
    assert (one["age"], one["apparent"], one["gender"]) == (20, 21.5, "male")
    assert (two["age"], two["apparent"], two["gender"]) == (30, 29.0, None)
    assert (one["votes"], one["voter_age"]) == ([20, 23], [33, None])
    assert (two["votes"], two["voter_age"]) == ([29], [None])
    assert (one["image"].size, one["image_face"].size) == ((8, 8), (4, 4))
    both = load_dataset([NAME, NAME], ["train", "test"], needs=["age"])
    assert both["age"][:] == [20, 30, 20, 30]
    with pytest.raises(ValueError, match="one split for each"):
        load_dataset([NAME, NAME], ["train"])
    with pytest.raises(ValueError, match="list of datasets"):
        load_dataset(NAME, ["train", "test"])


def test_an_overlap_compares_the_first_image(where: Any) -> None:
    pytest.importorskip("imagehash")
    from tysirai.data.overlap import _read

    build(*where)
    service.data_scan([where[1]])
    head, hashes = _read(NAME, "test")
    assert head["n"] == 2 and hashes.ids == ["test/1.png", "test/2.png"]


def test_a_missing_table_or_second_image(where: Any) -> None:
    build(*where)
    (where[1] / "votes_test.csv").unlink()
    (where[1] / "test/2.png_face.png").unlink()
    service.data_scan([where[1]])
    assert [r["image_face"] is None for r in load_dataset(NAME, "test")] == [False, True]
    assert len(load_dataset(NAME, "test", needs=["image_face"], missing="drop")) == 1
    assert load_dataset(NAME, "test", needs=["age"])["age"][:] == [20, 30]
    with pytest.raises(DataNotFoundError, match=r"votes_test\.csv.*missing"):
        load_dataset(NAME, "test", needs=["votes"])


@pytest.mark.parametrize(
    ("mean", "error"),
    [
        (MEAN + "1.png,20,21,m\n", "line 4: a second row"),
        (MEAN.replace("30,", "130,"), "line 3: age is '130'"),
        (MEAN.replace("30,", "nan,"), "line 3: age is 'nan'"),
        (MEAN.replace("21.5,m", "21.5,x"), "line 2: gender is 'x'"),
        (MEAN.replace("real", "years"), "no column.*real"),
        (MEAN.replace(",29,", ""), "line 3: a column is missing"),
    ],
)
def test_wrong_tables(where: Any, mean: str, error: str) -> None:
    build(*where, mean=mean)
    service.data_scan([where[1]])
    with pytest.raises(DataNotFoundError, match=error):
        load_dataset(NAME, "train")


def test_wrong_places(where: Any) -> None:
    table = TREE[2] | {"table": TREE[2]["table"] | {"of": "images/{file}"}}
    build(*where, tree=[*TREE[:2], table])
    service.data_scan([where[1]])
    with pytest.raises(DataNotFoundError, match="check `of`"):
        load_dataset(NAME, "train")
    table = {"path": "mean_{split}.csv", "table": {"of": "{file}", "columns": {"height": "real"}}}
    build(*where, tree=[TREE[0], table])
    with pytest.raises(CardError, match=r"no layers.*height"):
        DatasetCard.load(where[0] / "card.yaml")
    with pytest.raises(ValueError, match="columns name the layers"):
        TreeEntry.model_validate(table | {"field": "age"})
