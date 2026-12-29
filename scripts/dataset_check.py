"""Compare a variant of a dataset card with the original files, for its `check.yaml` (#1012).

    python scripts/dataset_check.py CIFAR-10 release --originals FOLDER --copy FOLDER \
        --out check.yaml --page samples.html

`--originals` has the files as released, `--copy` the variant that the loader reads. The steps of
`tysirai.catalog.checks` made here are the files, the number of samples, what `load_dataset` gives
for each medium, and the labels of each layer. The other side of the comparison is a reader in this
file (`READERS`), written from the description of the dataset and without the loader, the makers and
the label readers of TysirAI, so that one error cannot be in both.

Every label is compared. The content is compared for every sample of a split of up to 100,000, else
for 10,000 random ones (`--seed`). With a difference nothing is written until `--issue` gives the
number of its issue.

A dataset with several sensors also needs the step `same_moment`, which is not written yet: it
comes with the first one of them (#1021).

`--page` writes 20 random samples with their labels, as the loader gives them, to an HTML file for
the last step, which a person does. The page holds samples of the dataset: it is not published.

Built on: numpy, pillow, tysirai.data.loaders (the side that is checked), tysirai.catalog.checks.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import html
import io
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

import tysirai
from tysirai.catalog.cards import CARD_FILE, DatasetCard
from tysirai.catalog.checks import ALL_UP_TO, AT_RANDOM, Check, CheckFile, variant_hash
from tysirai.catalog.scanner import Registry, scan
from tysirai.data.loaders import load_dataset

ROOT = Path(__file__).resolve().parents[1]
SHOWN = 20


@dataclass(frozen=True)
class File:
    """An original file; `md5` when the official page gives it."""

    name: str
    url: str | None = None
    md5: str | None = None


@dataclass
class Split:
    """A split as the reader of this script finds it, in the order of the rows of the card."""

    labels: Mapping[str, Sequence[Any]]
    """Layer to one label per sample."""
    content: Callable[[int], Mapping[str, np.ndarray]]
    """Row to its media, each as an array."""


@dataclass
class Original:
    splits: dict[str, Split]
    names: dict[str, list[str]] = field(default_factory=dict)
    """Layer to its class names in the order of the numbers, from the original files."""


@dataclass(frozen=True)
class Reader:
    files: tuple[File, ...]
    read: Callable[[Path], Original]
    note: str | None = None


def _cifar10(folder: Path) -> Original:
    """Records of 3,073 bytes: the label, then the red, green and blue plane of 32 x 32."""
    parts = {}
    with tarfile.open(folder / "cifar-10-binary.tar.gz") as tar:
        for member in tar:
            if member.isfile() and (file := tar.extractfile(member)) is not None:
                parts[Path(member.name).name] = file.read()

    def split(names: list[str]) -> Split:
        rows = np.frombuffer(b"".join(parts[n] for n in names), np.uint8).reshape(-1, 3073)
        return Split(
            {"label": rows[:, 0].tolist()},
            lambda i: {"image": rows[i, 1:].reshape(3, 32, 32).transpose(1, 2, 0)},
        )

    return Original(
        {
            "train": split([f"data_batch_{i}.bin" for i in (4, 3, 2, 5, 1)]),
            "test": split(["test_batch.bin"]),
        },
        {"label": parts["batches.meta.txt"].decode().split()},
    )


READERS = {
    "tysirai/CIFAR-10": Reader(
        (
            File(
                "cifar-10-binary.tar.gz",
                "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz",
                "c32a1d4ab5d03f1284b67883e8d87530",
            ),
        ),
        _cifar10,
        "The training rows are compared in the order data_batch_4, 3, 2, 5, 1 of the card.",
    ),
}


def _digest(path: Path, name: str) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, name).hexdigest()


def _array(value: Any) -> np.ndarray:
    return np.asarray(value)  # an image as it is stored: no conversion of its mode


def difference(ours: np.ndarray, theirs: np.ndarray) -> float | None:
    """The largest difference of a value; None for another shape or type, 0 when equal."""
    if ours.shape != theirs.shape or ours.dtype != theirs.dtype:
        return None
    if np.array_equal(ours, theirs):
        return 0.0
    return float(np.abs(ours.astype(np.float64) - theirs.astype(np.float64)).max())


def compare(
    card: DatasetCard,
    variant: str,
    reader: Reader,
    originals: Path,
    loaded: Mapping[str, Any],
    *,
    seed: int = 0,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """The steps of a variant that a script can do, and the differences found: one line for each
    medium and each layer. `loaded` has a `datasets.Dataset` of
    the loader for each split."""
    spec = card.variants[variant]
    media = [name for name in card.samples.media if name not in spec.without]
    layers = [name for name in card.layers if name not in spec.without]
    problems: dict[str, list[str]] = {name: [] for name in ("files", "count", *media, *layers)}
    for file in reader.files:
        if file.md5 and _digest(originals / file.name, "md5") != file.md5:
            problems["files"].append(f"{file.name}: not the MD5 of the official page")
    original = reader.read(originals)
    found = {name: len(next(iter(s.labels.values()))) for name, s in original.splits.items()}
    wanted = {name: card.splits[name].size for name in spec.splits}
    if found != wanted:
        problems["count"].append(f"original {found}, card {wanted}")
    for name in layers:
        names = original.names.get(name)
        if names and ", ".join(names) not in " ".join(card.layers[name].scheme.split()):
            problems[name].append(f"the card does not name the classes {names}")

    lines: dict[str, dict[str, Any]] = {n: {"compared": 0, "differ": 0} for n in (*media, *layers)}
    unread: set[str] = set()
    for split, theirs in original.splits.items():
        ours = loaded[split]
        n = min(len(ours), found[split])
        if len(ours) != found[split]:
            problems["count"].append(f"{split}: the loader gives {len(ours)}, not {found[split]}")
        if len(set(ours["sample_id"])) != len(ours):
            problems["count"].append(f"{split}: a sample id is repeated")
        for layer in layers:
            if layer not in theirs.labels or layer not in ours.column_names:
                unread.add(layer)
                continue
            given = getattr(ours.features[layer], "names", None)
            if given and given != original.names.get(layer):
                problems[layer].append(f"{split}: the loader has the classes {given}")
            pairs = zip(ours[layer][:n], theirs.labels[layer][:n], strict=True)
            wrong = [i for i, (a, b) in enumerate(pairs) if a != b]
            lines[layer]["compared"] += n
            lines[layer]["differ"] += len(wrong)
            if wrong:
                problems[layer].append(f"{split}: {len(wrong)} labels differ, rows {wrong[:3]}")
        rows = np.arange(n)
        if found[split] > ALL_UP_TO:
            rows = np.sort(np.random.default_rng(seed).choice(n, min(n, AT_RANDOM), replace=False))
            for medium in media:
                lines[medium]["seed"] = seed
        shown = [medium for medium in media if medium in ours.column_names]
        unread |= set(media) - set(shown)
        content = ours.select_columns(shown)
        for i in rows.tolist() if shown else []:
            row, truth = content[i], theirs.content(i)
            for medium in shown:
                if medium not in truth:
                    unread.add(medium)
                    continue
                line = lines[medium]
                line["compared"] += 1
                gap = difference(_array(row[medium]), truth[medium])
                if gap == 0:
                    continue
                line["differ"] += 1
                if gap is not None:
                    line["max_difference"] = max(gap, line.get("max_difference", 0.0))
                if line["differ"] <= 3:
                    what = "another size or type" if gap is None else f"by up to {gap}"
                    problems[medium].append(f"{split} row {i} differs: {what}")

    def step(name: str) -> dict[str, Any]:
        line = lines.get(name, {})
        if problems[name]:
            return {"result": "failed", **line}
        if name in unread:
            return {"result": "not_run", "note": "No reader yet.", **line}
        if line and problems["count"]:  # with a wrong number, equal rows are not enough
            return {"result": "not_run", "note": "The number of samples is wrong.", **line}
        return {"result": "passed", **line}

    steps: dict[str, dict[str, Any]] = {
        "files": step("files"),
        "count": {**step("count"), "found": found},
        "loader": {name: step(name) for name in media},
        "labels": {name: step(name) for name in layers},
    }
    return steps, [f"{name}: {text}" for name, given in problems.items() for text in given]


def page(card: DatasetCard, loaded: Mapping[str, Any], seed: int) -> str:
    """20 random samples of all splits with their labels, as the loader gives them."""
    places = [(split, i) for split, data in loaded.items() for i in range(len(data))]
    picked = np.random.default_rng(seed).choice(len(places), min(SHOWN, len(places)), replace=False)
    cells = []
    for split, i in (places[k] for k in sorted(picked.tolist())):
        row, shown = loaded[split][i], []
        for name, value in row.items():
            if isinstance(value, Image.Image):
                buffer = io.BytesIO()
                value.save(buffer, "PNG")
                data = base64.b64encode(buffer.getvalue()).decode()
                shown.insert(0, f'<img alt="" src="data:image/png;base64,{data}">')
                continue
            names = getattr(loaded[split].features[name], "names", None)
            text = f"{value} {names[value]}" if names and value is not None else str(value)
            shown.append(f"<div><b>{html.escape(name)}</b> {html.escape(text)}</div>")
        cells.append(f"<figure>{''.join(shown)}</figure>")
    schemes = "".join(
        f"<p><b>{html.escape(name)}</b>: {html.escape(layer.scheme)}</p>"
        for name, layer in card.layers.items()
    )
    title = html.escape(f"{card.name}@{card.version}: {len(cells)} random samples, seed {seed}")
    return (
        f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{title}</title>'
        "<style>body{font:16px sans-serif;margin:2rem}main{display:grid;gap:1rem;"
        "grid-template-columns:repeat(auto-fill,minmax(200px,1fr))}figure{margin:0}"
        "img{width:192px;height:192px;object-fit:contain;image-rendering:pixelated}</style>"
        f"<h1>{title}</h1><p>Do the labels fit the samples? This page is not published.</p>"
        f"{schemes}<main>{''.join(cells)}</main></html>"
    )


def _commit() -> str:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    if git("status", "--porcelain", "--untracked-files=no", "--", "src", "scripts"):
        raise SystemExit("commit the changes in src and scripts first: the record names the commit")
    return git("rev-parse", "HEAD")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("dataset", help="name of the card, e.g. CIFAR-10")
    parser.add_argument("variant")
    parser.add_argument("--originals", type=Path, required=True, help="folder of the release")
    parser.add_argument("--copy", type=Path, required=True, help="folder of the variant")
    parser.add_argument("--catalog", type=Path, default=ROOT / "catalog")
    parser.add_argument("--out", type=Path, help="check.yaml to write or to complete")
    parser.add_argument("--page", type=Path, help="HTML file with random samples, for step 5")
    parser.add_argument("--issue", type=int, help="number of the issue about a difference")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    card = DatasetCard.load(args.catalog / "datasets" / args.dataset / CARD_FILE)
    reader = READERS.get(card.name)
    if reader is None:
        raise SystemExit(f"{card.name}: no reader in this script yet")
    ref = f"{card.name}@{card.version}"
    commit = _commit() if args.out else None
    with tempfile.TemporaryDirectory() as folder:  # not the registry of the user
        registry = Registry(Path(folder) / "data.json")
        copies = [c for c in scan([args.copy], [card], registry, verify=True)
                  if c.variant == args.variant]  # fmt: skip
        if len(copies) != 1 or not copies[0].complete:
            raise SystemExit(f"{ref}: no complete copy of the variant {args.variant} in --copy: "
                             f"{[c.summary() for c in copies]}")  # fmt: skip
        registry.update(copies, [args.copy])
        cards = [args.catalog / "datasets"]
        loaded = {split: load_dataset(ref, split, registry=registry, catalogs=cards)
                  for split in card.variants[args.variant].splits}  # fmt: skip
    steps, problems = compare(card, args.variant, reader, args.originals, loaded, seed=args.seed)
    print("\n".join(problems) or "no difference")
    print(yaml.safe_dump(steps, sort_keys=False), end="")
    if args.page:
        args.page.write_text(page(card, loaded, args.seed), encoding="utf-8")
    if not args.out:
        return
    if problems and args.issue is None:
        sys.exit("not written: open an issue about the difference and give --issue")
    for step in (steps["files"], steps["count"], *steps["loader"].values(),
                 *steps["labels"].values()):  # fmt: skip
        if step["result"] == "failed":
            step["issue"] = args.issue
    entry = Check.model_validate(
        {
            "variant": args.variant,
            "files_sha256": variant_hash(card.variants[args.variant]),
            "date": dt.date.today(),
            "tysirai": tysirai.__version__,
            "commit": commit,
            "compared_with": "original",
            "originals": [
                {"name": f.name, "url": f.url, "bytes": (args.originals / f.name).stat().st_size,
                 "sha256": _digest(args.originals / f.name, "sha256")}
                for f in reader.files
            ],
            "steps": {**steps, "by_eye": {"result": "not_run"}},
            "note": reader.note,
        }
    )  # fmt: skip
    others = []
    if args.out.is_file():
        old = CheckFile.model_validate(yaml.safe_load(args.out.read_text(encoding="utf-8")))
        others = [c for c in old.checks if c.variant != args.variant and old.card == ref]
    file = CheckFile(check="check/1", card=ref, checks=[*others, entry])
    data = file.model_dump(mode="json", exclude_none=True, exclude_defaults=False)
    args.out.write_text(yaml.safe_dump(data, sort_keys=False, width=100), encoding="utf-8")
    print(f"{args.out}: {entry.mark}")


if __name__ == "__main__":
    main()
