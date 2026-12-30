"""The `files` section of a dataset card (`dataset-card/3`): the tree and the list of the files.

A card of the format 3 describes one copy of the official release:

- `files.yaml`, the tree: where the files are, as patterns such as `part{n}/{age}_{gender}_*`;
- the list, for example `manifests/release.tsv.gz`: one line per file, with its size.

The list is readable (`path`, `size`, `sha256`) or hidden (`size`, `code`), for names that hold
personal data or that the license does not allow to publish. The code of a file is the SHA-256 of
its path, a line break and the SHA-256 of its content, so a scan recognizes the file on the disk
of the user and the public list says nothing about it. A readable file has a code too, so the
scanner knows only codes. A column `split` names the split of a file; a card with one split needs
none.

Built on: pydantic, gzip, re.
"""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import re
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from tysirai.core.schema import load_yaml
from tysirai.hosts.integrity import check_relative

__all__ = ["Alternative", "Archive", "DatasetFiles", "EarlierVersion", "Listed", "file_code", "name_pattern", "read_listed", "read_tree"]

TREE_FILE = "files.yaml"
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
NonEmpty = Annotated[str, Field(min_length=1)]
Line = Annotated[str, Field(pattern=r"^[^\r\n]*\S[^\r\n]*$")]
_SHA256 = re.compile(r"[0-9a-f]{64}")
_PIECE = re.compile(r"(\{\w+(?::[1-9][0-9]*)?\}|\*)")
_COLUMNS = {frozenset({"path", "size", "sha256"}), frozenset({"size", "code"})}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Archive(_Strict):
    """One archive of the official release."""

    url: str = Field(pattern=r"^https?://")
    size: int = Field(gt=0)
    sha256: Sha256


class AlternativeFiles(_Strict):
    """How the files of an alternative are recognized and which sample each belongs to."""

    list: NonEmpty
    """Like the list of the card, relative to it, with one more column: `sample`, the code of the
    file of the card that shows the same sample, empty when there is none."""
    sha256: Sha256
    """Of the list, which is not in the `sha256` section of the card."""
    tree: tuple[NonEmpty, ...] = Field(min_length=1)
    """Path patterns, as in `files.yaml`."""


class Alternative(_Strict):
    """Data of the dataset from somebody other than its authors (`alternatives` of a card), such
    as a copy of files that the official page no longer has. It is never used in place of the
    official files: a user asks for it by name."""

    what: Line
    url: str = Field(pattern=r"^https?://")
    """The page."""
    revision: NonEmpty | None = None
    """The commit of the page that was read, when it has one."""
    by: Line
    """Who gives it, for example `py97, not the authors`."""
    replaces: Line | None = None
    """What the official source no longer has."""
    same_as_official: bool | Literal["unknown"]
    """Whether the files are those of the authors, compared by content."""
    differs: Line | None = None
    license_note: Line | None = None
    archives: dict[NonEmpty, Archive] = Field(default_factory=dict)
    """By file name, for `tysirai data download --alternative`; none when only the page is known."""
    checked: dt.date
    field: NonEmpty | None = None
    """The name of its images as a medium of the samples, for example `image_cropped`."""
    files: AlternativeFiles | None = None

    @model_validator(mode="after")
    def _check(self) -> Alternative:
        if (self.field is None) != (self.files is None):
            raise ValueError("field and files are given together")
        if self.files is not None:
            for path in (self.files.list, *self.files.tree):
                check_relative(path)
        return self


class EarlierVersion(_Strict):
    """An earlier version of the card whose sample ids name the same samples in this one, which
    can have more (`same_samples` of a card)."""

    splits: NonEmpty | None = None
    """The benchmark whose parts have the names of the splits of that version, when they are not
    splits of this card, for example `age/utkface-5splits@v1`."""


class DatasetFiles(_Strict):
    """The `files` section of a card: one copy of the release."""

    format: NonEmpty
    """File format, for example `image-folder` for one image per file."""
    tree: Literal["files.yaml"] = "files.yaml"
    """The folder tree, beside the card; it can also read labels from the names."""
    list: NonEmpty
    """The list of the files, relative to the card."""
    names: Literal["readable", "hidden"]
    hidden_because: Line | None = None
    code: Line | None = None
    """For the reader of a card: how the codes of a hidden list are made."""
    listed: Line | None = None
    """What the list has, when it is not complete."""
    archives: dict[NonEmpty, Archive] = Field(default_factory=dict)
    """The archives of the release, by file name (`tysirai data download`)."""

    @model_validator(mode="after")
    def _check(self) -> DatasetFiles:
        check_relative(self.list)
        if (self.names == "hidden") != (self.hidden_because is not None):
            raise ValueError("hidden_because: given for hidden names, and only for them")
        return self


class TreeEntry(_Strict):
    """One place of the folder tree (`tree` of `files.yaml`)."""

    path: NonEmpty
    """A `{part}` is made of digits, `_` and `-`, unless it is a layer whose values are words;
    `*` is anything inside one name. `{part:2}` has two characters, for names without a separator
    such as `001A02`."""
    field: NonEmpty | list[NonEmpty] | None = None
    """The media or layers that the files hold."""
    labels: Literal["in the name"] | None = None
    """The parts with the name of a layer are its labels."""
    read: NonEmpty | None = None
    """The function that reads the layer `field` from the file, for example `points.pts@1`. The
    file belongs to the image whose name has the same parts and the same text at each `*`."""
    required: bool = False
    about: Line | None = None

    @model_validator(mode="after")
    def _check(self) -> TreeEntry:
        if self.read is not None and (not isinstance(self.field, str) or self.labels is not None):
            raise ValueError("read: for a file with one layer, named by `field`, and no `labels`")
        return self


def name_pattern(text: str, words: Collection[str] = ()) -> re.Pattern[str]:
    """The regular expression of a file name or path with `{part}` and `*`; a part that comes
    again must have the same text. The parts `words` can have letters."""
    out, seen = "", set()
    for piece in _PIECE.split(text):
        if piece == "*":
            out += "([^/]*)"
        elif _PIECE.fullmatch(piece):
            name, _, width = piece[1:-1].partition(":")
            many = f"{{{width}}}" if width else "+?"
            kind = "[^/]" if name in words else "[0-9_-]"
            out += f"(?P={name})" if name in seen else f"(?P<{name}>{kind}{many})"
            seen.add(name)
        else:
            out += re.escape(piece)
    return re.compile(out)


def file_code(path: str, sha256: str) -> str:
    """The code of a file in a hidden list."""
    return hashlib.sha256(f"{path}\n{sha256}".encode()).hexdigest()


@dataclass(frozen=True)
class Listed:
    """The files of a card of the format 3, read from its tree and its list."""

    tree: list[TreeEntry]
    names: dict[str, str]
    """Code of each file to its name in a report: the path, or the code when it is hidden."""
    sizes: dict[str, int]
    """Code of each file to its size."""
    splits: dict[str, frozenset[str]]
    """Split to the codes of its files."""
    patterns: list[tuple[int, re.Pattern[str]]]
    """Of each place of the tree: the number of parts of the path, and its pattern."""
    hidden: bool
    key: str = "files"
    """The variant name of a copy: `files`, or the name of the alternative."""
    samples: dict[str, str] = field(default_factory=dict)
    """Of an alternative: code of each file to the code of the file of the card with its sample."""

    def fits(self, path: str) -> bool:
        """Whether a path, relative to the folder of the copy, is a place of the tree."""
        return any(p.fullmatch(path) for _, p in self.patterns)

    def labels(self, path: str, layers: dict[str, Any]) -> dict[str, Any]:
        """The labels in the name of a file, by the first place of the tree that it fits: the
        meaning of a stored value, or a number in the range of the layer. A layer that the place
        does not name is missing. `layers` are those of the card."""
        fits = (
            (entry, found)
            for entry, (_, pattern) in zip(self.tree, self.patterns, strict=True)
            if (found := pattern.fullmatch(path)) is not None
        )
        entry, found = next(fits, (None, None))
        if entry is None or found is None or entry.labels is None:
            return {}
        out: dict[str, Any] = {}
        for name, text in found.groupdict().items():
            if (layer := layers.get(name)) is None:
                continue
            if layer.values is not None:
                if text not in layer.values:
                    raise ValueError(f"{path}: {name} is {text!r}, the card has {[*layer.values]}")
                out[name] = layer.values[text]
            elif layer.range is not None:
                low, high = layer.range
                if not text.isdigit() or not low <= int(text) <= high:
                    raise ValueError(f"{path}: {name} is {text!r}, the card has {low} to {high}")
                out[name] = int(text)
            else:
                out[name] = text
        return out

    def place(self, path: str) -> tuple[TreeEntry, tuple[Any, ...]] | None:
        """The place of the tree that a file has, and its parts and the texts at each `*`, which a
        file with a layer has in common with its image."""
        for entry, (_, pattern) in zip(self.tree, self.patterns, strict=True):
            if (found := pattern.fullmatch(path)) is not None:
                named = set(pattern.groupindex.values())
                stars = [t for i, t in enumerate(found.groups(), start=1) if i not in named]
                return entry, (*sorted(found.groupdict().items()), *stars)
        return None

    def beside(self, images: Iterable[str], others: Iterable[str]) -> dict[str, dict[str, str]]:
        """Of each layer in a file of its own: the image to the file. Raises `ValueError`."""
        out: dict[str, dict[Any, str]] = {
            str(entry.field): {} for entry in self.tree if entry.read is not None
        }
        for path in others if out else ():
            if (found := self.place(path)) is not None and found[0].read is not None:
                files = out[str(found[0].field)]
                if found[1] in files:
                    raise ValueError(f"{files[found[1]]} and {path} have the same parts")
                files[found[1]] = path
        keys = {image: found[1] for image in images if (found := self.place(image)) is not None}
        return {
            field: {image: files[key] for image, key in keys.items() if key in files}
            for field, files in out.items()
        }

    def folder_of(self, path: Path) -> Path | None:
        """The folder of the copy that a file would belong to, by its last names."""
        for count, pattern in self.patterns:
            parts = path.parts
            if len(parts) > count and pattern.fullmatch("/".join(parts[-count:])):
                return Path(*parts[:-count])
        return None

    def found(self, folder: Path) -> Iterator[str]:
        """The files under `folder` that are a place of the tree, sorted."""
        paths = {
            p.relative_to(folder).as_posix()
            for entry in self.tree
            for p in folder.glob(re.sub(r"\*+", "*", _PIECE.sub("*", entry.path)))
            if p.is_file()
        }
        return iter(sorted(p for p in paths if self.fits(p)))


def read_tree(folder: Path, card: str) -> dict[str, Any]:
    """`files.yaml` of a card folder, which must name its card; empty when there is none."""
    path = folder / TREE_FILE
    if not path.is_file():
        return {}
    data = load_yaml(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("files") != "files/1":
        raise ValueError(f"{TREE_FILE}: expected files: files/1")
    if unknown := sorted(set(data) - {"files", "card", "archives", "tree"}):
        raise ValueError(f"{TREE_FILE}: unknown fields {unknown}")
    if data.get("card") != card:
        raise ValueError(f"{TREE_FILE} is of {data.get('card')}, not of {card}")
    return data


def read_listed(
    files: DatasetFiles, folder: Path, card: str, splits: dict[str, int], words: Collection[str]
) -> Listed:
    """The tree and the list of a card; `splits` are the splits of the card with their sizes, and
    `words` the layers whose values in a file name can have letters.
    Raises `ValueError` or `OSError`."""
    try:
        data = read_tree(folder, card)
    except yaml.YAMLError as exc:
        raise ValueError(f"{TREE_FILE}: {exc}") from None
    tree = [TreeEntry.model_validate(entry) for entry in data.get("tree") or []]
    if not tree:
        raise ValueError(f"{TREE_FILE}: no tree")
    for entry in tree:
        check_relative(entry.path)
    names, sizes, by_split, _ = _read_list(
        folder / files.list, files.names == "hidden", list(splits)
    )
    if files.format == "image-folder":  # one sample per file
        for split, size in splits.items():
            if len(by_split[split]) != size:
                raise ValueError(
                    f"{files.list}: {len(by_split[split])} files of split {split!r}, "
                    f"the card says {size}"
                )
    return Listed(
        tree, names, sizes, {k: frozenset(v) for k, v in by_split.items()}, _patterns(tree, words),
        files.names == "hidden",
    )  # fmt: skip


def read_alternative(key: str, item: Alternative, hidden: bool, folder: Path) -> Listed:
    """The tree and the list of an alternative with images; `hidden` is for the names of the card.
    Raises `ValueError` or `OSError`."""
    assert item.files is not None
    path = folder / item.files.list
    if hashlib.sha256(path.read_bytes()).hexdigest() != item.files.sha256:
        raise ValueError(f"{item.files.list} does not match its SHA-256")
    whole = f"alternative {key}"
    names, sizes, by_split, samples = _read_list(path, hidden, [whole], linked=True)
    tree = [TreeEntry(path=p, field=item.field) for p in item.files.tree]
    codes = {whole: frozenset(by_split[whole])}
    return Listed(tree, names, sizes, codes, _patterns(tree), hidden, key, samples)


def _patterns(
    tree: list[TreeEntry], words: Collection[str] = ()
) -> list[tuple[int, re.Pattern[str]]]:
    return [(entry.path.count("/") + 1, name_pattern(entry.path, words)) for entry in tree]


def read_table(path: Path) -> tuple[list[str], list[list[str]]]:
    """The header and the lines of a TSV, compressed or not."""
    raw = path.read_bytes()
    text = (gzip.decompress(raw) if path.suffix == ".gz" else raw).decode("utf-8")
    header, *lines = [line.split("\t") for line in text.splitlines()] or [[]]
    for number, line in enumerate(lines, start=2):
        if len(line) != len(header):
            raise ValueError(f"{path.name}: line {number}: expected {len(header)} columns")
    return header, lines


def _read_list(
    path: Path, hidden: bool, splits: list[str], linked: bool = False
) -> tuple[dict[str, str], dict[str, int], dict[str, set[str]], dict[str, str]]:
    """Of a list: code to name, code to size, split to codes, and code to `sample` if `linked`."""
    header, lines = read_table(path)
    if linked != ("sample" in header):
        raise ValueError(f"{path.name}: the column sample is for the list of an alternative")
    columns = frozenset(header) - {"split", "sample"}
    if columns not in _COLUMNS or len(set(header)) != len(header) or ("code" in columns) != hidden:
        want = "size, code" if hidden else "path, size, sha256"
        raise ValueError(f"{path.name}: expected the columns {want}, and split if needed")
    if "split" not in header and len(splits) != 1:
        raise ValueError(f"{path.name}: a card with several splits needs the column split")
    names: dict[str, str] = {}
    sizes: dict[str, int] = {}
    samples: dict[str, str] = {}
    seen: set[str] = set()
    by_split: dict[str, set[str]] = {s: set() for s in splits}
    for number, line in enumerate(lines, start=2):
        row = dict(zip(header, line, strict=True))
        where = f"{path.name}: line {number}"
        if not _SHA256.fullmatch(row["code" if hidden else "sha256"]) or not row["size"].isdigit():
            raise ValueError(f"{where}: not a size and a SHA-256")
        if hidden:
            code = name = row["code"]
        else:
            name = row["path"]
            check_relative(name)
            code = file_code(name, row["sha256"])
        if code in names:
            raise ValueError(f"{where}: the file is listed twice")
        names[code] = name
        sizes[code] = int(row["size"])
        if sample := row.get("sample"):
            if sample in seen:
                raise ValueError(f"{where}: another file has the same sample")
            seen.add(sample)
            samples[code] = sample
        split = row.get("split", splits[0])
        if split and split not in by_split:
            raise ValueError(f"{where}: the card has no split {split!r}")
        if split:  # a file of no split, such as a file of labels, has an empty one
            by_split[split].add(code)
    return names, sizes, by_split, samples
