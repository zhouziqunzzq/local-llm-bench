"""Prompt-size corrections learned from server usage."""
from statistics import fmean, median

from pydantic import Field

from .config import Content, Settings


class Correction(Settings):
    scale: float = Field(gt=0)
    bias: float = 0
    append_bias: float = 0
    fit_min: int = Field(ge=0)
    fit_max: int = Field(ge=0)

    def estimate(self, raw_count: int, step: int = 0) -> int:
        return max(0, round(self.scale * raw_count + self.bias + self.append_bias * step))


class Calibration(Settings):
    version: int = Field(default=1, ge=1, le=1)
    source: dict[str, str | int | None]
    corrections: dict[Content, Correction]

    def estimate(self, raw_count: int, content: Content, step: int = 0) -> int:
        correction = self.corrections.get(content)
        if correction is None:
            raise ValueError(f"Calibration contains no observations for {content}.")
        return correction.estimate(raw_count, step)


def fit_correction(samples: list[tuple[int, int]], increments: list[tuple[int, int]]) -> Correction:
    """Fit one-message sizes, then estimate per-turn framing from paired deltas."""
    if len({raw for raw, _ in samples}) < 2:
        raise ValueError("Calibration needs at least two distinct input sizes per content type.")
    xs, ys = zip(*samples, strict=True)
    center_x, center_y = fmean(xs), fmean(ys)
    scale = sum((x - center_x) * (y - center_y) for x, y in samples)
    scale /= sum((x - center_x) ** 2 for x in xs)
    if scale <= 0:
        raise ValueError("Server usage did not increase with input size.")
    return Correction(
        scale=scale, bias=center_y - scale * center_x,
        append_bias=median([reported - scale * raw for raw, reported in increments]) if increments else 0,
        fit_min=min(ys), fit_max=max(ys),
    )
