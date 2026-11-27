"""Clean/preserve SGD with independent learning rates and proposal norm caps."""

from __future__ import annotations

from dataclasses import dataclass
import math

from mpd.inference.jointdual_ablation import AblationCostGuide, AblationSampler, AblationSettings
from mpd.inference.space_time_guidance import _clip_per_candidate


@dataclass(frozen=True)
class CleanSweepSettings(AblationSettings):
    clean_sgd_decoupled: bool = True
    guidance_mode: str = "clean_preserve"
    ddim_injection: str = "preserve"
    timing_optimizer: str = "sgd"
    space_update_norm: float = 0.08
    timing_update_norm: float = 0.02
    guide_buffer_m: float = 0.02
    clean_space_sgd_lr: float = 0.04
    clean_timing_sgd_lr: float = 0.02
    space_update_norm_end: float | None = None
    ee_position_weight: float = 1.0
    ee_orientation_weight: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        if self.clean_sgd_decoupled is not True:
            raise ValueError("clean_sgd_decoupled must be True")
        if (
            self.guidance_mode != "clean_preserve"
            or self.resolved_ddim_injection != "preserve"
            or self.timing_optimizer != "sgd"
            or self.goal_weight_end != 1.0
        ):
            raise ValueError("clean sweep requires clean_preserve, SGD and fixed goal=1")
        for name in ("clean_space_sgd_lr", "clean_timing_sgd_lr", "ee_position_weight", "ee_orientation_weight"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(name + " must be finite and positive")
        end = self.space_update_norm_end
        if end is not None and (not math.isfinite(end) or not 0 < end <= self.space_update_norm):
            raise ValueError("space_update_norm_end must be positive and no greater than the initial cap")

    def space_cap_at(self, progress):
        end = self.space_update_norm if self.space_update_norm_end is None else self.space_update_norm_end
        progress = min(1.0, max(0.0, progress))
        return self.space_update_norm + (end - self.space_update_norm) * progress

    def effective_dict(self):
        result = super().effective_dict()
        # Inherited base LR/clip fields are not used by this sampler. Export the
        # actual fixed LRs and dynamically equivalent gradient thresholds instead.
        for name in ("space_lr", "timing_lr", "space_clip", "timing_clip"):
            result.pop(name)
        result.update(
            sampler_family="jointdual_clean_sweep",
            clean_sweep_semantics_version=1,
            effective_space_sgd_lr=self.clean_space_sgd_lr,
            effective_timing_optimizer_lr=self.clean_timing_sgd_lr,
            gradient_clip="per_candidate_l2_update_cap_divided_by_fixed_lr",
            space_gradient_clip_start=self.space_update_norm / self.clean_space_sgd_lr,
            space_gradient_clip_end=self.space_cap_at(1.0) / self.clean_space_sgd_lr,
            timing_gradient_clip=self.timing_update_norm / self.clean_timing_sgd_lr,
            update_cap_schedule="linear_across_guided_outer_steps; constant_within_each_inner_loop",
            learning_rate_schedule="constant",
            step_cap_scope="clean_sgd_proposal_before_spatial_clamp_and_duration_backtrack",
            goal_weighting="fixed_se3_log_translation_and_rotation_blocks",
        )
        return result


class CleanSweepCostGuide(AblationCostGuide):
    def evaluate(self, p, z):
        total, parts, context, state = super().evaluate(p, z)
        cfg = self.ablation
        if cfg.ee_position_weight != 1.0:
            total = total + (cfg.ee_position_weight - 1.0) * parts["ee_position"]
        if cfg.ee_orientation_weight != 1.0:
            total = total + (cfg.ee_orientation_weight - 1.0) * parts["ee_orientation"]
        return total, parts, context, state

    def propose_updates(self, gp, gz, settings):
        cap = settings.space_cap_at(getattr(self, "guidance_progress", 0.0))
        # clip(g, U / lr) * lr equals clip(lr * g, U). This order also
        # reproduces the historical .08/.02 baseline bit for bit (clips 2/1).
        gp, pn, pc = _clip_per_candidate(gp, cap / settings.clean_space_sgd_lr)
        gz, zn, zc = _clip_per_candidate(gz, settings.timing_update_norm / settings.clean_timing_sgd_lr)
        return (settings.clean_space_sgd_lr * gp, settings.clean_timing_sgd_lr * gz, pn, zn, pc, zc)

    def step_metadata(self, settings):
        progress = getattr(self, "guidance_progress", 0.0)
        return dict(
            clean_sgd_decoupled=True,
            guidance_progress=progress,
            space_update_cap=settings.space_cap_at(progress),
            timing_update_cap=settings.timing_update_norm,
            effective_space_sgd_lr=settings.clean_space_sgd_lr,
            effective_timing_sgd_lr=settings.clean_timing_sgd_lr,
            ee_position_weight=settings.ee_position_weight,
            ee_orientation_weight=settings.ee_orientation_weight,
        )


class CleanSweepSampler(AblationSampler):
    def make_guide(self, original):
        return CleanSweepCostGuide(original, self.settings)
