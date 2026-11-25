"""Opt-in Route B inference for the JointDual planning demos."""

from dataclasses import asdict

from mpd.inference.routeb_sweep import RouteBSweepSampler, RouteBSweepSettings
from scripts.runtime.jointdual_runtime_engine import JointDualMpdRuntimeEngine


class RouteBSweepRuntimeEngine(JointDualMpdRuntimeEngine):
    def __init__(self, *, ablation_identity, space_update_norm=0.08, **kwargs):
        super().__init__(**kwargs)
        self.ablation_identity = ablation_identity
        settings = asdict(self.settings)
        settings.update(
            steps=15,
            guide_steps=6,
            guide_fraction=0.333,
            skip_type="quadratic",
            eta=0.5,
            refinement_steps=0,
            record_gradient_statistics=False,
            space_update_norm=space_update_norm,
        )
        self.settings = RouteBSweepSettings(**settings)
        self.sampler = RouteBSweepSampler(self.model, self.settings)

    def health(self):
        return dict(
            super().health(), ablation=self.ablation_identity, effective_sampler_settings=self.settings.effective_dict()
        )

    def plan(self, raw_request, *, oracle_world=None):
        try:
            result = super().plan(raw_request, oracle_world=oracle_world)
            result.result_payload["jointdual_ablation"] = dict(
                self.ablation_identity, effective_sampler_settings=self.settings.effective_dict()
            )
            return result
        finally:
            self.last_plan_diagnostics.update(
                ablation=self.ablation_identity,
                effective_sampler_settings=self.settings.effective_dict(),
                ablation_guide_statistics=getattr(self.sampler, "last_guide_statistics", []),
            )
