from __future__ import annotations

from io import BytesIO
from pathlib import Path

from PIL import Image, ImageColor, ImageDraw


CANVAS_SIZE = 200


class DigitalCanvas:
    def __init__(
        self,
        size: int = CANVAS_SIZE,
        background: str = "#f4f1e8",
    ) -> None:
        self.size = size
        self.image = Image.new("RGB", (size, size), self._color(background))
        self.draw = ImageDraw.Draw(self.image)

    @staticmethod
    def _color(value: str) -> tuple[int, int, int]:
        try:
            return ImageColor.getrgb(value)[:3]
        except ValueError as exc:
            raise ValueError(f"Invalid color {value!r}; use a CSS color or hex value.") from exc

    def _check_points(
        self,
        points: list[list[int]],
        minimum: int,
    ) -> tuple[list[tuple[int, int]], bool]:
        if len(points) < minimum:
            raise ValueError(f"At least {minimum} points are required.")
        checked: list[tuple[int, int]] = []
        was_clipped = False
        for point in points:
            if len(point) != 2:
                raise ValueError("Each point must contain exactly an x and y coordinate.")
            x, y = point
            clipped_point = (
                max(0, min(x, self.size - 1)),
                max(0, min(y, self.size - 1)),
            )
            was_clipped = was_clipped or clipped_point != (x, y)
            checked.append(clipped_point)
        return checked, was_clipped

    @staticmethod
    def _normalize_width(width: int) -> int:
        return max(1, min(int(width), 24))

    @staticmethod
    def _width_note(requested: int, actual: int) -> str:
        if requested == actual:
            return ""
        return f" Requested width {requested}px was clamped to {actual}px."

    @staticmethod
    def _points_note(was_clipped: bool) -> str:
        if not was_clipped:
            return ""
        return " Points outside the canvas were clipped to its edge."

    def draw_stroke(
        self,
        points: list[list[int]],
        color: str,
        width: int = 3,
    ) -> str:
        checked_points, points_were_clipped = self._check_points(points, minimum=2)
        requested_width = width
        width = self._normalize_width(width)
        self.draw.line(
            checked_points,
            fill=self._color(color),
            width=width,
            joint="curve",
        )
        return (
            f"Drew a {width}px stroke through {len(checked_points)} points."
            f"{self._width_note(requested_width, width)}"
            f"{self._points_note(points_were_clipped)}"
        )

    def draw_ellipse(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        fill: str | None,
        outline: str | None = None,
        width: int = 2,
    ) -> str:
        requested_width = width
        width = self._normalize_width(width)
        left, right = sorted((x0, x1))
        top, bottom = sorted((y0, y1))
        left, right = max(0, left), min(self.size, right)
        top, bottom = max(0, top), min(self.size, bottom)
        if left >= right or top >= bottom:
            return "Skipped ellipse: its bounds do not cover a visible area on the canvas."
        self.draw.ellipse(
            (left, top, right, bottom),
            fill=self._color(fill) if fill else None,
            outline=self._color(outline) if outline else None,
            width=width,
        )
        return (
            f"Drew an ellipse within ({left}, {top})-({right}, {bottom})."
            f"{self._width_note(requested_width, width)}"
        )

    def draw_polygon(
        self,
        points: list[list[int]],
        fill: str,
        outline: str | None = None,
        width: int = 2,
    ) -> str:
        checked_points, points_were_clipped = self._check_points(points, minimum=3)
        requested_width = width
        width = self._normalize_width(width)
        self.draw.polygon(
            checked_points,
            fill=self._color(fill),
            outline=self._color(outline) if outline else None,
            width=width,
        )
        return (
            f"Drew a polygon with {len(checked_points)} vertices."
            f"{self._width_note(requested_width, width)}"
            f"{self._points_note(points_were_clipped)}"
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.image.save(path, format="PNG")

    def png_bytes(self) -> bytes:
        buffer = BytesIO()
        self.image.save(buffer, format="PNG")
        return buffer.getvalue()
