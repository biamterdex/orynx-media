"""Arabic and Latin text with Pillow + libraqm (shaping and right-to-left layout)."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import ImageFont, features

BRAND = Path(__file__).parent / "brand"
FONTS = {"ar_bold": "IBMPlexSansArabic-Bold.ttf", "ar_medium": "IBMPlexSansArabic-Medium.ttf",
         "ar_regular": "IBMPlexSansArabic-Regular.ttf", "latin": "Inter-Variable.ttf"}
PALETTE = {"background": (250, 247, 242), "accent": (184, 74, 34), "gold": (194, 142, 43), "text": (28, 30, 36)}


def raqm_available() -> bool:
    return bool(features.check("raqm"))


@lru_cache(maxsize=128)
def _font(name: str, size: int, weight: int | None) -> ImageFont.FreeTypeFont:
    font = ImageFont.truetype(str(BRAND / "fonts" / FONTS[name]), size, layout_engine=ImageFont.Layout.RAQM)
    if weight is not None:
        axes = font.get_variation_axes()
        font.set_variation_by_axes([min(a["maximum"], max(a["minimum"], weight if a["name"] == b"Weight" else
                                                           size if a["name"] == b"Optical size" else a["default"]))
                                    for a in axes])
    return font


@dataclass(frozen=True)
class Style:
    lang: str
    weight: str  # bold | medium | regular

    def font(self, size: int) -> ImageFont.FreeTypeFont:
        if self.lang == "ar":
            return _font(f"ar_{self.weight}", size, None)
        return _font("latin", size, {"bold": 750, "medium": 550, "regular": 420}[self.weight])

    def kwargs(self) -> dict:
        return {"direction": "rtl", "language": "ar"} if self.lang == "ar" else {"direction": "ltr", "language": "en"}


def width(text: str, font, style: Style) -> float:
    return font.getlength(text, **style.kwargs())


def wrap(text: str, font, style: Style, max_width: float) -> list[str]:
    lines: list[str] = []
    for word in text.split():
        cand = f"{lines[-1]} {word}" if lines else word
        if lines and width(cand, font, style) <= max_width:
            lines[-1] = cand
        else:
            lines.append(word)
    return lines


def balanced(text: str, font, style: Style, max_width: float) -> list[str]:
    """As many lines as a greedy wrap, but even (no lone last word)."""
    lines = wrap(text, font, style, max_width)
    if len(lines) < 2:
        return lines
    lo, hi = max_width * 0.4, max_width
    for _ in range(14):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if len(wrap(text, font, style, mid)) <= len(lines) else (mid, hi)
    return wrap(text, font, style, hi)
