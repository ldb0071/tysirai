"""The functions of TysirAI for `apply` in a protocol file (`tysirai.catalog.derived`).

Built on: Pillow.
"""

from __future__ import annotations

from typing import Any

from tysirai.catalog.derived import register_function


@register_function("image.gray@1")
def gray(image: Any) -> Any:
    """An image without its colors, with three equal channels."""
    return image.convert("L").convert("RGB")


@register_function("image.resize@1")
def resize(image: Any, width: int, height: int) -> Any:
    """An image in another size, with bicubic interpolation; its shape is not kept."""
    from PIL import Image

    return image.convert("RGB").resize((width, height), Image.Resampling.BICUBIC)


@register_function("number.round@1")
def round_number(value: float, step: float = 1) -> float | int:
    """A number to the nearest multiple of `step`; a half goes to the even multiple."""
    found = round(value / step) * step
    return int(found) if float(found).is_integer() else found
