"""Changed test images: how much of its score does a model keep when the images get worse?

    corruptions: {set: corruptions/basic@v1, levels: [1, 3, 5]}   # in a protocol

The evaluator runs the model on the images as they are, then once for every change and level. A
change is applied to the decoded image at its own size, before the prefix and the model read it.
The random numbers come from the sample id, the change and the level, so every model sees the same
changed images, whatever the batch size and the shards.

A set is a name with a version and its functions. `corruptions/basic@v1` has five, with the levels
1 to 5. The levels of `noise`, `blur`, `jpeg` and `contrast` are those of ImageNet-C (Hendrycks and
Dietterich, 2019); no change moves the content, so labels, boxes and masks stay right:

1. `noise`: Gaussian noise on every pixel, the same on the three channels of a gray image.
2. `blur`: Gaussian blur. The width is given for an image whose short side is 224 pixels, and grows
   with the image.
3. `jpeg`: JPEG compression, with halved color resolution.
4. `contrast`: the values move towards the mean of their channel.
5. `brightness`: a darker image, every value times a factor.

A released set never changes: another function or level is a new version (`@v2`). A pack adds a set
with `register_corruptions` when it is imported, and says there whether a change may move the
content: detection and segmentation refuse such a set.

Built on: numpy (`RandomState`, whose stream is frozen), Pillow (blur and JPEG).
"""

from __future__ import annotations

import hashlib
import io
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from tysirai.eval.protocol import Protocol

__all__ = [
    "BASIC",
    "Corruption",
    "Function",
    "corrupt",
    "corruption_set",
    "may_move",
    "register_corruptions",
    "summary",
    "table",
]

BASIC = "corruptions/basic@v1"
SET = r"[a-z0-9_-]+/[a-z0-9_-]+@v[0-9]+"
LEVELS = 5
_CHANGE = re.compile(r"[a-z][a-z0-9_]*")

Function = Callable[[np.ndarray, int, np.random.RandomState], np.ndarray]
"""`(image, level, random numbers) -> image`: `uint8` pixels `(H, W, 3)`, the level from 1 to 5, and
the generator of this sample, change and level."""
_sets: dict[str, dict[str, Function]] = {}
_moves: dict[str, bool] = {}


@dataclass(frozen=True)
class Corruption:
    """One change of a set at one level; its text, `noise-3`, names its predictions file."""

    set: str
    name: str
    level: int

    def __str__(self) -> str:
        return f"{self.name}-{self.level}"


def register_corruptions(
    name: str, functions: Mapping[str, Function], *, moves: bool = True
) -> None:
    """Register the set `name` (for example `corruptions/basic@v1`), a function per change.
    `moves=False` says that no change moves the content of an image. Only such a set is used for
    detection and segmentation, since the boxes and the masks stay where they are."""
    if not re.fullmatch(SET, name) or not all(_CHANGE.fullmatch(f) for f in functions):
        raise ValueError(f"{name!r}: a set has the name <pack>/<name>@v<N>, a change a plain name")
    if not functions:
        raise ValueError(f"the corruptions {name!r} have no change")
    if name in _sets and (_sets[name], _moves[name]) != (dict(functions), moves):
        raise ValueError(f"the corruptions {name!r} are already registered")
    _sets[name], _moves[name] = dict(functions), moves


def corruption_set(name: str) -> Mapping[str, Function]:
    """The functions of the set `name`, in the order in which they run; read-only, since a
    released set never changes."""
    if name not in _sets:
        from tysirai.core.registry import load_plugins

        load_plugins()  # packs register their sets on import
    if name not in _sets:
        raise LookupError(f"no corruptions {name!r}; the installed sets are {sorted(_sets)}")
    return MappingProxyType(_sets[name])


def may_move(name: str) -> bool:
    """Whether a change of the set `name` may move the content of an image."""
    corruption_set(name)  # loads the packs, and refuses an unknown name
    return _moves[name]


def corrupt(image: Any, change: Corruption, sample: str) -> Any:
    """The PIL image `image` (RGB) of the sample `sample` after `change`."""
    from PIL import Image

    key = hashlib.sha256(f"{change.name}\n{change.level}\n{sample}".encode()).digest()
    rng = np.random.RandomState(np.frombuffer(key, dtype="<u4"))
    pixels = np.asarray(image)
    made = corruption_set(change.set)[change.name](pixels, change.level, rng)
    if made.shape != pixels.shape or made.dtype != np.uint8:
        raise ValueError(f"{change.set}: {change.name} must give uint8 pixels of the same size")
    return Image.fromarray(made)


def _pixels(values: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def _noise(x: np.ndarray, level: int, rng: np.random.RandomState) -> np.ndarray:
    share = (0.08, 0.12, 0.18, 0.26, 0.38)[level - 1]
    gray = bool((x == x[..., :1]).all())
    return _pixels(x + 255 * share * rng.standard_normal((*x.shape[:2], 1 if gray else 3)))


def _blur(x: np.ndarray, level: int, rng: np.random.RandomState) -> np.ndarray:
    from PIL import Image, ImageFilter

    width = (1, 2, 3, 4, 6)[level - 1] * min(x.shape[:2]) / 224
    return np.asarray(Image.fromarray(x).filter(ImageFilter.GaussianBlur(width)))


def _jpeg(x: np.ndarray, level: int, rng: np.random.RandomState) -> np.ndarray:
    from PIL import Image

    file = io.BytesIO()
    quality = (25, 18, 15, 10, 7)[level - 1]
    Image.fromarray(x).save(file, "JPEG", quality=quality, subsampling="4:2:0")
    return np.asarray(Image.open(file).convert("RGB"))


def _contrast(x: np.ndarray, level: int, rng: np.random.RandomState) -> np.ndarray:
    kept = (0.4, 0.3, 0.2, 0.1, 0.05)[level - 1]
    mean = x.mean(axis=(0, 1), keepdims=True)
    return _pixels(mean + kept * (x - mean))


def _brightness(x: np.ndarray, level: int, rng: np.random.RandomState) -> np.ndarray:
    return _pixels(x * (0.7, 0.5, 0.35, 0.25, 0.15)[level - 1])


register_corruptions(
    BASIC,
    {
        "noise": _noise,
        "blur": _blur,
        "jpeg": _jpeg,
        "contrast": _contrast,
        "brightness": _brightness,
    },
    moves=False,
)


def _scored(protocol: Protocol, scores: Any) -> int:
    """The samples that every metric of the protocol scores: not those that the prefix dropped,
    nor those without an answer when a metric leaves them out (most score them as wrong)."""
    from tysirai.eval.metrics.card import card_for

    cards = [card_for(protocol.family, metric) for metric in protocol.metrics]
    left_out = any(card.missing == "excluded" for card in cards)
    return int(scores.n if left_out else scores.n + getattr(scores, "failures", 0))


def summary(
    protocol: Protocol, scores: Mapping[str, Any], changed: Iterable[tuple[str, Corruption, Any]]
) -> dict[str, Any]:
    """The `corruptions` of `metrics.json`: per dataset the metrics for every change and level,
    their mean, and the loss, how much worse that mean is than the score on the images as they
    are (above 0 is worse, for every metric). `n` counts the scored samples: a change with another
    count than the usual one has the scores of other samples, so there is no mean and no loss.
    `scores` holds the usual scores of each dataset."""
    from tysirai.eval.metrics.card import card_for

    assert protocol.corruptions is not None
    datasets: dict[str, Any] = {
        name: {"n": _scored(protocol, usual), "scores": {}} for name, usual in scores.items()
    }
    for name, change, found in changed:
        levels = datasets[name]["scores"].setdefault(change.name, {})
        levels[str(change.level)] = {
            "n": _scored(protocol, found),
            **{m: found.get(m) for m in protocol.metrics},
        }
    for name, own in datasets.items():
        own["mean"], own["loss"] = {}, {}
        passes = [level for levels in own["scores"].values() for level in levels.values()]
        same = all(level["n"] == own["n"] for level in passes)
        for metric in protocol.metrics:
            values = [level[metric] for level in passes]
            clean, mean = scores[name].get(metric), None
            if same and None not in values:  # undefined at one level: no mean over the others
                mean = sum(values) / len(values)
            sign = 1 if card_for(protocol.family, metric).direction == "higher" else -1
            own["mean"][metric] = mean
            own["loss"][metric] = None if None in (mean, clean) else sign * (clean - mean)
    given = protocol.corruptions.model_dump(mode="json")
    return {**given, "primary": protocol.primary, "datasets": datasets}


def table(metrics: Mapping[str, Any]) -> list[str]:
    """The lines that show the primary metric for every change and level, from the metrics of a
    run."""

    def cell(value: float | None) -> str:
        return "-" if value is None else f"{value:.4f}"

    found = metrics["corruptions"]
    metric = found["primary"]
    lines = []
    for name, own in found["datasets"].items():
        clean = metrics["datasets"][name][metric]
        lines.append(f"{name}: {metric} {cell(clean)} on the images as they are")
        rows = {found["set"]: [f"level {k}" for k in found["levels"]]}
        for change, levels in own["scores"].items():
            each = [levels[str(k)] for k in found["levels"]]
            rows[change] = [
                cell(x[metric]) + ("" if x["n"] == own["n"] else f" ({x['n']})") for x in each
            ]
        width = max(9, *(len(x) for row in rows.values() for x in row)) + 2
        for first, row in rows.items():
            lines.append(f"  {first:<22}{''.join(f'{x:<{width}}' for x in row)}".rstrip())
        worse = own["loss"][metric]
        said = "" if worse is None else f", {abs(worse):.4f} {'worse' if worse >= 0 else 'better'}"
        lines.append(f"  mean {cell(own['mean'][metric])}{said}")
        if any(x["n"] != own["n"] for levels in own["scores"].values() for x in levels.values()):
            lines.append(
                f"  (n): scored samples, where not {own['n']}; no mean over different samples"
            )
    return lines
