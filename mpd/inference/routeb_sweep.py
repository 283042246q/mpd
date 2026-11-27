"""Opt-in Route B clean guidance with a position-only weight schedule."""

from __future__ import annotations

from dataclasses import dataclass
import math

from mpd.inference.jointdual_clean_sweep import CleanSweepSettings, CleanSweepCostGuide, CleanSweepSampler


@dataclass(frozen=True)
class RouteBSweepSettings(CleanSweepSettings):
    ee_position_weight_end: float | None = None

    def __post_init__(self):
        super().__post_init__()
        end = self.ee_position_weight_end
        if end is not None and (not math.isfinite(end) or end <= 0):
            raise ValueError("position end weight must be finite and positive")

    def position_weight_at(self, progress):
        end = self.ee_position_weight if self.ee_position_weight_end is None else self.ee_position_weight_end
        return self.ee_position_weight + (end - self.ee_position_weight) * min(1.0, max(0.0, progress))

    def effective_dict(self):
        return dict(
            super().effective_dict(),
            ee_position_weight_end=self.ee_position_weight_end,
            position_weight_schedule="linear_across_guided_outer_steps; fixed_within_inner_loop",
        )


class RouteBSweepGuide(CleanSweepCostGuide):
    def evaluate(self, p, z):
        total, parts, context, state = super().evaluate(p, z)
        weight = self.ablation.position_weight_at(getattr(self, "guidance_progress", 0.0))
        # super already applied the initial position weight. Orientation stays fixed.
        total = total + (weight - self.ablation.ee_position_weight) * parts["ee_position"]
        return total, parts, context, state

    def step_metadata(self, settings):
        data = super().step_metadata(settings)
        data["ee_position_weight"] = settings.position_weight_at(data["guidance_progress"])
        return data


class RouteBSweepSampler(CleanSweepSampler):
    def make_guide(self, original):
        return RouteBSweepGuide(original, self.settings)
