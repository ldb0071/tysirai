"""Checks of a dataset against its original files: `check.yaml` (#1012).

A check compares one variant of a card with the files of the official release: the files, the
number of samples, what the loader gives for each medium, the labels of each layer, for several
sensors that the files of a sample are of one moment, and a look at random samples by a person.
The file is not part of the card, so it does not change the hash of the card:

    <catalog>/datasets/<name>/check.yaml

The mark of a dataset is computed from the steps and never written. When the files, the splits,
the columns or the label reader of a variant change, its check is out of date and does not count.

Built on: pydantic, PyYAML.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import urllib.parse
from collections.abc import Mapping
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from tysirai.catalog.cards import CARD_FILE, DatasetCard, Variant
from tysirai.core.schema import load_yaml

__all__ = ["CHECK_FILE", "Check", "CheckFile", "Mark", "load_checks", "mark", "variant_hash"]

CHECK_FILE = "check.yaml"
ALL_UP_TO = 100_000
"""The content of a medium is compared for every sample of a split up to this size, ..."""
AT_RANDOM = 10_000
"""... and at least this many random ones of a larger split."""

Mark = Literal["problem", "not checked", "checked by script", "checked by a person"]
_ORDER: tuple[Mark, ...] = (
    "problem", "not checked", "checked by script", "checked by a person"
)  # fmt: skip
_SENSORS = {"point-cloud", "array", "time-series"}
"""Media that are recorded by a sensor beside a camera."""
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Issue = Annotated[int, Field(ge=1)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Original(_Strict):
    """One file as it was released: an archive or a label file."""

    name: Annotated[str, Field(min_length=1)]
    url: str | None = None
    """Its public address; None when it needs an account."""
    bytes: Annotated[int, Field(ge=1)]
    sha256: Sha256

    @model_validator(mode="after")
    def _is_public(self) -> Original:
        windows = PureWindowsPath(self.name)
        if PurePosixPath(self.name).is_absolute() or windows.drive or windows.root:
            raise ValueError(f"{self.name}: a local path is not published")
        if self.url is not None:
            parts = urllib.parse.urlsplit(self.url)
            if parts.scheme not in ("http", "https") or not parts.hostname or "@" in parts.netloc:
                raise ValueError("url: expected a public http or https address without a user")
        return self


class Step(_Strict):
    """The result of one step."""

    result: Literal["passed", "failed", "not_run"]
    issue: Issue | None = None
    """The issue about the difference that was found."""
    note: str | None = None
    """For example why a medium was not checked, or a unit or an order of the classes that was
    mapped before the comparison."""

    @model_validator(mode="after")
    def _has_an_issue(self) -> Step:
        if (self.result == "failed") != (self.issue is not None):
            raise ValueError("a failed step names its `issue`, and only a failed one")
        return self


class Count(Step):
    """The number of samples per split of the original."""

    found: dict[str, int] = Field(default_factory=dict)


class Compared(Step):
    """Samples compared one by one."""

    compared: Annotated[int, Field(ge=0)] = 0
    differ: Annotated[int, Field(ge=0)] = 0
    seed: int | None = None
    """The seed of the random samples, when not all were compared."""

    @model_validator(mode="after")
    def _agrees(self) -> Compared:
        if self.differ > self.compared:
            raise ValueError("more samples differ than were compared")
        if self.result == "passed" and (self.differ or not self.compared):
            raise ValueError("a passed step compared samples, and none differs")
        return self


class Loader(Compared):
    """What the loader gives for one medium against a separate reader of the original."""

    max_difference: Annotated[float, Field(gt=0)] | None = None
    """The largest difference of a value, for images that were compressed again."""


class ByEye(Step):
    """Random samples with their labels, seen by a person."""

    date: dt.date | None = None
    samples: Annotated[int, Field(ge=1)] | None = None
    seed: int | None = None

    @model_validator(mode="after")
    def _says_what_was_seen(self) -> ByEye:
        if self.result == "passed" and None in (self.date, self.samples, self.seed):
            raise ValueError("by_eye: `date`, `samples` and `seed` are missing")
        return self


class Steps(_Strict):
    files: Step
    count: Count
    loader: dict[str, Loader]
    """Per medium of the card."""
    labels: dict[str, Compared]
    """Per layer of the card."""
    same_moment: Compared | None = None
    """That the files of a sample belong together in time, for a dataset with several sensors."""
    by_eye: ByEye


class Check(_Strict):
    """The check of one variant."""

    variant: str
    files_sha256: Sha256
    """`variant_hash` of the variant that was checked."""
    date: dt.date
    tysirai: str
    commit: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    compared_with: Literal["original", "copy", "parent"]
    """`copy`: the official files were not available; `parent`: the dataset is cut from another
    one. `note` says which."""
    originals: Annotated[list[Original], Field(min_length=1)]
    steps: Steps
    note: str | None = None

    @model_validator(mode="after")
    def _names_the_other_files(self) -> Check:
        if self.compared_with != "original" and not self.note:
            raise ValueError(f"compared_with: {self.compared_with}: `note` says what was used")
        return self

    @property
    def mark(self) -> Mark:
        """The mark of these steps, whatever the state of the card."""
        s = self.steps
        moment = [] if s.same_moment is None else [s.same_moment]
        steps = [s.files, s.count, *s.loader.values(), *s.labels.values(), *moment]
        script = [step.result for step in steps]
        if "failed" in (*script, s.by_eye.result):
            return "problem"
        if any(result != "passed" for result in script):
            return "not checked"
        return "checked by a person" if s.by_eye.result == "passed" else "checked by script"


class CheckFile(_Strict):
    """The content of `check.yaml`."""

    check: Literal["check/1"]
    card: Annotated[str, Field(pattern=r"^[\w.-]+/[\w.-]+@v[1-9][0-9]*$")]
    checks: Annotated[list[Check], Field(min_length=1)]

    @model_validator(mode="after")
    def _one_per_variant(self) -> CheckFile:
        if len({c.variant for c in self.checks}) != len(self.checks):
            raise ValueError("checks: a variant is given twice")
        return self


def variant_hash(variant: Variant) -> str:
    """The SHA-256 of what decides the samples of a variant: its files, their splits and order,
    the columns and the label reader. Where the copy is stored does not matter."""
    parts = variant.model_dump(mode="json", include={"files", "splits", "columns", "labels"})
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def mark(card: DatasetCard, file: CheckFile | None) -> Mark:
    """The mark of a dataset: the lowest of its variants. A variant without a check, or with one
    that is out of date, is not checked."""
    checks = {c.variant: c for c in file.checks} if file is not None else {}
    marks: list[Mark] = [
        checks[name].mark
        if name in checks and checks[name].files_sha256 == variant_hash(variant)
        else "not checked"
        for name, variant in card.variants.items()
    ]
    return min(marks, key=_ORDER.index, default="not checked")


def load_checks(catalog: str | Path) -> dict[Path, tuple[DatasetCard, CheckFile]]:
    """Every `check.yaml` of a catalog with its card, by its path. Raises `ValueError` with the
    problems of all of them. A check that is out of date is not a problem: see `mark`."""
    found: dict[Path, tuple[DatasetCard, CheckFile]] = {}
    problems: list[str] = []
    root = Path(catalog)
    for path in sorted(root.glob(f"datasets/*/{CHECK_FILE}")):
        try:
            file = CheckFile.model_validate(load_yaml(path.read_text(encoding="utf-8")))
            card = DatasetCard.load(path.with_name(CARD_FILE))
            if file.card != f"{card.name}@{card.version}":
                raise ValueError(f"{file.card}: the card is {card.name}@{card.version}")
            for check in file.checks:
                _check_sizes(card, check)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            problems.append(f"{path.relative_to(root).as_posix()}: {exc}")
        else:
            found[path] = card, file
    if problems:
        raise ValueError("\n".join(problems))
    return found


def _check_sizes(card: DatasetCard, check: Check) -> None:
    """The numbers of the steps that passed must fit the splits of the card."""
    variant = card.variants.get(check.variant)
    if variant is None:
        raise ValueError(f"{check.variant}: the card has no such variant")
    if check.files_sha256 != variant_hash(variant):
        return  # of an earlier state of the card
    sizes = {name: card.splits[name].size for name in variant.splits}
    steps, total = check.steps, sum(sizes.values())
    count = steps.count
    if count.result == "passed" and count.found != sizes:
        raise ValueError(f"{check.variant}: count: found {count.found}, the card has {sizes}")
    kinds = card.samples.media
    lines: dict[str, tuple[Mapping[str, Compared], set[str], int]] = {
        "loader": (
            steps.loader,
            set(kinds),
            sum(n if n <= ALL_UP_TO else AT_RANDOM for n in sizes.values()),
        ),
        "labels": (steps.labels, set(card.layers), total),
    }
    for step_name, (given, names, _) in lines.items():
        expected = names - set(variant.without)
        if set(given) != expected:
            raise ValueError(
                f"{check.variant}: {step_name}: one line for each of {sorted(expected)}, "
                f"found {sorted(given)}"
            )
    present = [kinds[name] for name in steps.loader if kinds[name] != "text"]
    if len(present) > 1 and _SENSORS & set(present) and steps.same_moment is None:
        raise ValueError(f"{check.variant}: several sensors: `same_moment` is missing")
    found = [
        (f"{step_name}.{name}", step, wanted)
        for step_name, (given, _, wanted) in lines.items()
        for name, step in given.items()
    ]
    if steps.same_moment is not None:
        found.append(("same_moment", steps.same_moment, total))
    for name, step, wanted in found:
        if step.result != "passed":
            continue
        if not wanted <= step.compared <= total:
            raise ValueError(
                f"{check.variant}: {name}: {step.compared} samples compared, expected "
                f"{wanted} to {total}"
            )
        if step.compared < total and step.seed is None:
            raise ValueError(f"{check.variant}: {name}: not all samples: `seed` is missing")
