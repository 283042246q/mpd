"""Opt-in JD inference ablations with request-local physical-guide optimizations."""

from dataclasses import asdict, dataclass
import math
import time

import torch

from mpd.inference.factorized_sampler import ddim_update
from mpd.inference.jointdual_guidance import JointDualCostGuide
from mpd.inference.jointdual_sampler import JointDualSampler, JointDualSettings, JointSampleResult, schedule
from mpd.inference.space_time_guidance import _clip_per_candidate


@dataclass(frozen=True)
class AblationSettings(JointDualSettings):
    guidance_mode: str = "clean_recompute"
    ddim_injection: str = "auto"
    timing_optimizer: str = "sgd"
    space_update_norm: float = 0.02
    timing_update_norm: float = 0.02
    guide_buffer_m: float = 0.0
    goal_weight_end: float = 1.0
    decoupled_backtrack: bool = False

    @property
    def resolved_ddim_injection(self):
        if self.ddim_injection == "auto":
            return "preserve" if self.guidance_mode == "clean_preserve" else "recompute"
        return self.ddim_injection

    def effective_dict(self):
        return dict(
            asdict(self),
            guidance_semantics_version=3,
            resolved_ddim_injection=self.resolved_ddim_injection,
            space_guidance_factor=1.0,
            timing_cost_geometry="noisy" if self.guidance_mode == "noisy_joint" else "clean",
            timing_cost_variable="clean",
            effective_space_sgd_lr=self.space_update_norm / self.space_clip,
            effective_timing_optimizer_lr=(
                self.timing_lr if self.timing_optimizer == "adam" else self.timing_update_norm / self.timing_clip
            ),
        )

    def __post_init__(self):
        super().__post_init__()
        if self.guidance_mode not in (
            "clean_recompute",
            "clean_preserve",
            "noisy_space",
            "noisy_joint",
            "noisy_adam_inner",
            "clean_adam_inner",
        ):
            raise ValueError("unknown ablation guidance mode")
        if self.ddim_injection not in ("auto", "preserve", "recompute"):
            raise ValueError("unknown DDIM injection mode")
        if self.timing_optimizer not in ("sgd", "adam"):
            raise ValueError("unknown timing optimizer")
        if any(
            not math.isfinite(v) or v <= 0
            for v in (self.space_update_norm, self.timing_update_norm, self.goal_weight_end)
        ):
            raise ValueError("update norms and goal weight must be positive and finite")
        if not math.isfinite(self.guide_buffer_m) or self.guide_buffer_m < 0:
            raise ValueError("guide buffer must be nonnegative and finite")
        # SGD proposal caps are obtained by scaling the existing clipped gradients.
        # Keeping both the norm and a separately configurable LR would be redundant.
        if self.space_clip <= 0 or self.timing_clip <= 0:
            raise ValueError("ablation gradient clipping limits must be positive")
        if self.space_lr != 0.01 or self.timing_lr != 0.02:
            raise ValueError("use update_norm options; base learning rates are frozen")


class AblationCostGuide(JointDualCostGuide):
    """One request owns one Adam state, reset by constructing this guide."""

    def __init__(self, original, settings):
        from types import SimpleNamespace

        self.ablation = settings
        if settings.decoupled_backtrack and original.codec.representation != "c":
            raise ValueError("decoupled backtracking is supported only for c")
        # Only the guide receives the enlarged buffer. Engine/validator geometry,
        # collision margin, ranking, forecast and exported trajectories are unchanged.
        collision = SimpleNamespace(**vars(original.collision))
        collision.margin = original.collision.margin + settings.guide_buffer_m
        super().__init__(
            original.codec,
            collision,
            original.world,
            original.q_start,
            original.ee_goal,
            cost_points=original.cost_points,
            settings=original.settings,
            gradient_backend=getattr(original, "gradient_backend", "autograd"),
            throw_goal=getattr(original, "throw_goal", None),
        )
        self.release_phases = getattr(original, "release_phases", None)
        self.goal_weight = 1.0
        self._adam_m = self._adam_v = None
        self._adam_step = 0
        self._space_evaluation = None
        self._space_factor = 1.0

    def evaluate(self, p, z):
        total, parts, context, state = super().evaluate(p, z)
        if self.goal_weight != 1.0:
            total = total + (self.goal_weight - 1.0) * (parts["ee_position"] + parts["ee_orientation"])
        return total, parts, context, state

    def backtrack(self, p, z, proposed_p, proposed_z, baseline_duration=None):
        return self._duration_backtrack(
            p, z, proposed_p, proposed_z, baseline_duration, decoupled=self.ablation.decoupled_backtrack
        )

    @torch.enable_grad()
    def refine(self, p, z, settings):
        pp = p.detach().requires_grad_()
        zz = z.detach().requires_grad_()
        clean_context = None
        if self._space_evaluation is None:
            total, _, clean_context, _ = self.evaluate(pp, zz)
            gp, gz = self._guidance_gradients(total, pp, zz)
        else:
            # Both modes optimize clean p/z without denoiser backward. Only the
            # geometry at which the timing gradient is evaluated differs.
            noisy = self._space_evaluation.detach().requires_grad_()
            if settings.guidance_mode == "noisy_joint":
                total, _, _, _ = self.evaluate(noisy, zz)
                gp, gz = torch.autograd.grad(total.sum(), (noisy, zz))
            else:
                space_cost, _, _, _ = self.evaluate(noisy, zz.detach())
                (gp,) = torch.autograd.grad(space_cost.sum(), (noisy,))
                time_cost, _, clean_context, _ = self.evaluate_time(p, zz)
                (gz,) = torch.autograd.grad(time_cost.sum(), (zz,))
        # noisy_joint evaluated a different spatial path; recompute its clean baseline.
        duration = clean_context["duration"].detach() if clean_context is not None else None
        del clean_context
        finite = torch.isfinite(gp).flatten(1).all(-1) & torch.isfinite(gz).all(-1)
        gp = torch.where(finite[:, None, None], gp, torch.zeros_like(gp))
        gz = torch.where(finite[:, None], gz, torch.zeros_like(gz))
        dp, dz, pn, zn, pc, zc = self.propose_updates(gp, gz, settings)
        proposed_p = (p - dp).clamp(-1, 1)
        proposed_z = z - dz
        with torch.no_grad():
            new_p, new_z, backtracks, rejected = self.backtrack(p, z, proposed_p, proposed_z, duration)
            trace = getattr(self, "trajectory_trace", None)
            if trace is not None:
                trace.updates(
                    p_gradient=gp,
                    z_gradient=gz,
                    p_gradient_norm=pn,
                    z_gradient_norm=zn,
                    p_clipped=pc,
                    z_clipped=zc,
                    before_p=p,
                    before_z=z,
                    proposal_p=p - dp,
                    proposal_z=z - dz,
                    projected_p=proposed_p,
                    projected_z=proposed_z,
                    backtracks=backtracks,
                    rejected=rejected,
                )
            actual_p = torch.linalg.vector_norm((new_p - p).flatten(1), dim=-1)
            actual_z = torch.linalg.vector_norm(new_z - z, dim=-1)
            keys = (
                "p_gradient_norm_mean",
                "z_gradient_norm_mean",
                "p_clipped_ratio",
                "z_clipped_ratio",
                "finite_ratio",
                "p_update_norm_mean",
                "p_update_norm_max",
                "z_update_norm_mean",
                "z_update_norm_max",
                "backtrack_mean",
                "backtrack_max",
                "rejected_ratio",
            )
            keys += ("p_proposal_norm_mean", "p_projected_norm_mean", "space_factor")
            values = torch.stack(
                (
                    pn.float().mean(),
                    zn.float().mean(),
                    pc.float().mean(),
                    zc.float().mean(),
                    finite.float().mean(),
                    actual_p.float().mean(),
                    actual_p.float().max(),
                    actual_z.float().mean(),
                    actual_z.float().max(),
                    backtracks.float().mean(),
                    backtracks.float().max(),
                    rejected.float().mean(),
                    torch.linalg.vector_norm(dp.flatten(1), dim=-1).mean(),
                    torch.linalg.vector_norm((proposed_p - p).flatten(1), dim=-1).mean(),
                    torch.as_tensor(self._space_factor, device=p.device, dtype=torch.float32),
                )
            ).detach()
            if not hasattr(self, "_pending_statistics"):
                self._pending_statistics = []
            self._pending_statistics.append(
                (
                    keys,
                    values,
                    dict(
                        goal_weight=self.goal_weight,
                        guide_buffer_m=settings.guide_buffer_m,
                        time_evaluation=(
                            "noisy"
                            if self._space_evaluation is not None and settings.guidance_mode == "noisy_joint"
                            else "clean"
                        ),
                        time_variable="clean",
                        space_evaluation="noisy" if self._space_evaluation is not None else "clean",
                        **self.step_metadata(settings),
                    ),
                )
            )
        return new_p.detach(), new_z.detach()

    def step_metadata(self, settings):
        return {}

    def propose_updates(self, gp, gz, settings):
        """Legacy proposal, also used as the regression control by new samplers."""
        gp, pn, pc = _clip_per_candidate(gp, settings.space_clip)
        gz, zn, zc = _clip_per_candidate(gz, settings.timing_clip)
        space_lr = settings.space_update_norm / settings.space_clip
        timing_lr = settings.timing_update_norm / settings.timing_clip
        dp = space_lr * gp * self._space_factor
        if self._space_evaluation is not None:
            dp, _, _ = _clip_per_candidate(dp, settings.space_update_norm)
        if settings.timing_optimizer == "adam":
            if self._adam_m is None:
                self._adam_m, self._adam_v = torch.zeros_like(gz), torch.zeros_like(gz)
            self._adam_step += 1
            self._adam_m = 0.9 * self._adam_m + 0.1 * gz.detach()
            self._adam_v = 0.999 * self._adam_v + 0.001 * gz.detach().square()
            m = self._adam_m / (1 - 0.9**self._adam_step)
            v = self._adam_v / (1 - 0.999**self._adam_step)
            dz = settings.timing_lr * m / (v.sqrt() + 1e-8)
            dz, _, _ = _clip_per_candidate(dz, settings.timing_update_norm)
        else:
            dz = timing_lr * gz
        return dp, dz, pn, zn, pc, zc

    def flush_statistics(self):
        """One small device-to-host transfer at request end, including failures."""
        pending = getattr(self, "_pending_statistics", [])
        if not pending:
            return
        rows = torch.stack([entry[1] for entry in pending]).cpu().tolist()
        for (keys, _, metadata), row in zip(pending, rows):
            metrics = dict(zip(keys, row))
            metrics["backtrack_max"] = int(metrics["backtrack_max"])
            self.statistics.append(dict(metrics, **metadata))
        pending.clear()


def preserve_epsilon_update(clean, epsilon, alpha, next_alpha, eta, noise=None):
    variance = ((1 - next_alpha) / (1 - alpha) * (1 - alpha / next_alpha)).clamp_min(0.0)
    sigma = float(eta) * variance.sqrt()
    result = next_alpha.sqrt() * clean + (1 - next_alpha - sigma.square()).clamp_min(0.0).sqrt() * epsilon
    return result + sigma * noise if noise is not None else result


class AblationSampler(JointDualSampler):
    """Same RNG draws, budgets and network as JD; opt-in guide/injection variants."""

    def make_guide(self, original):
        return AblationCostGuide(original, self.settings)

    @torch.no_grad()
    def sample(self, task, **kwargs):
        self._active_guide = None
        try:
            return self._sample(task, **kwargs)
        finally:
            guide = self._active_guide
            self._active_guide = None
            if guide is not None:
                guide.flush_statistics()
                guide.clear_geometry_cache()
                guide._space_evaluation = None

    @torch.no_grad()
    def _sample(
        self,
        task,
        *,
        world_features=None,
        world_mask=None,
        world_state=None,
        guide=None,
        generator=None,
        initial_state=None,
        encoded_world=None,
    ):
        if self.settings.guidance_mode in ("noisy_adam_inner", "clean_adam_inner"):
            raise ValueError("inner Adam modes require InnerAdamSampler")
        if initial_state is not None:
            raise ValueError("joint warm-start is not implemented")
        cfg, model = self.settings, self.model
        trace = getattr(self, "trajectory_trace", None)
        if guide is not None:
            original = guide
            guide = self.make_guide(original)
            if trace is not None:
                guide.trajectory_trace = trace
            self._active_guide = guide
            # The unmodified runtime exports this list also when no candidate passes.
            original.statistics = guide.statistics
        else:
            original = None
        self.last_guide_statistics = guide.statistics if guide is not None else []
        model.eval()
        n = len(task)
        args = dict(device=task.device, dtype=task.dtype, generator=generator)
        p, z = torch.randn((n, 16, 7), **args), torch.randn((n, 6), **args)

        def now():
            if task.is_cuda:
                torch.cuda.synchronize(task.device)
            return time.perf_counter()

        began = now()
        encoded = (
            encoded_world
            if encoded_world is not None
            else model.denoiser.encode_world(world_features, world_mask, world_state)
        )
        null = None
        if encoded is not None and cfg.cfg_scale != 1:
            null = model.denoiser.encode_world(world_features, world_mask, torch.full_like(world_state, 2))
        statistics = [dict(stage="world_encoding", elapsed_s=now() - began, denoiser_evaluations=0)]
        pairs = schedule(
            model.num_diffusion_steps,
            cfg.steps,
            skip_type=cfg.skip_type,
            seed=generator.initial_seed() if generator is not None else None,
        )
        active = math.ceil(len(pairs) * cfg.guide_fraction)
        for index, (step, following) in enumerate(pairs):
            if trace is not None:
                trace.begin(
                    branch="joint",
                    outer=index,
                    timestep=step,
                    following=following,
                    alpha=model.alphas_cumprod[step],
                    next_alpha=model.alphas_cumprod[following] if following >= 0 else 1.0,
                )
                trace.capture("noisy_input", p, z, kind="noisy")
            k = torch.full((n,), step, device=p.device, dtype=torch.long)
            began = now()
            ep, ez = model.denoiser(p, z, k, task, encoded_world=encoded)
            evaluations = 1
            if null is not None:
                up, uz = model.denoiser(p, z, k, task, encoded_world=null)
                ep, ez = up + cfg.cfg_scale * (ep - up), uz + cfg.cfg_scale * (ez - uz)
                evaluations += 1
            denoiser_s = now() - began
            a = model.alphas_cumprod[step]
            p0_raw = (p - (1 - a).sqrt() * ep) / a.sqrt()
            p0 = p0_raw.clamp(-1, 1)
            z0 = (z - (1 - a).sqrt() * ez) / a.sqrt()
            if trace is not None:
                trace.forward_count += evaluations - 1
                trace.capture(
                    "clean_pre",
                    p0,
                    z0,
                    extras=dict(epsilon_p=ep, epsilon_z=ez, unprojected_clean_p=p0_raw),
                    clean_semantics="network_prediction",
                )
            unguided_p0 = p0.clone()
            guided = guide is not None and index >= len(pairs) - active
            began = now()
            if guided:
                progress = (index - (len(pairs) - active)) / max(1, active - 1)
                guide.guidance_progress = progress
                guide.goal_weight = 1 + (cfg.goal_weight_end - 1) * progress
                for inner in range(cfg.guide_steps):
                    if trace is not None:
                        trace.inner(inner)
                    if cfg.guidance_mode in ("noisy_space", "noisy_joint"):
                        # Virtual noisy trajectory evolves with the guided clean
                        # estimate, while keeping the original forward-noise component.
                        guide._space_evaluation = p + a.sqrt() * (p0 - unguided_p0)
                        # Apply the noisy-space descent direction in clean-step
                        # units, with no late-step sqrt((1-a)/a) attenuation.
                        guide._space_factor = 1.0
                    p0, z0 = guide.refine(p0, z0, cfg)
                    if trace is not None:
                        trace.capture("guide_post", p0, z0, clean_semantics="optimized_clean")
            guide_s = now() - began if guided else 0.0
            next_a = model.alphas_cumprod[following] if following >= 0 else a.new_tensor(1.0)
            pn = torch.randn(p.shape, **args) if cfg.eta else None
            zn = torch.randn(z.shape, **args) if cfg.eta else None
            if trace is not None:
                if guided and cfg.resolved_ddim_injection == "preserve":
                    deterministic_p = preserve_epsilon_update(p0, ep, a, next_a, cfg.eta)
                    deterministic_z = preserve_epsilon_update(z0, ez, a, next_a, cfg.eta)
                else:
                    deterministic_p = ddim_update(p, p0, a, next_a, eta=cfg.eta, noise=torch.zeros_like(p))
                    deterministic_z = ddim_update(z, z0, a, next_a, eta=cfg.eta, noise=torch.zeros_like(z))
                trace.capture("ddim_deterministic", deterministic_p, deterministic_z, kind="noisy")
            if guided and cfg.resolved_ddim_injection == "preserve":
                p = preserve_epsilon_update(p0, ep, a, next_a, cfg.eta, pn)
                z = preserve_epsilon_update(z0, ez, a, next_a, cfg.eta, zn)
            else:
                p = ddim_update(p, p0, a, next_a, eta=cfg.eta, noise=pn)
                z = ddim_update(z, z0, a, next_a, eta=cfg.eta, noise=zn)
            if trace is not None:
                trace.capture("after_noise", p, z, kind="noisy", extras=dict(noise_p=pn, noise_z=zn))
            if not torch.isfinite(p).all() or not torch.isfinite(z).all():
                raise ValueError("nonfinite joint sampler state")
            statistics.append(
                dict(
                    step=step,
                    following=following,
                    guided=guided,
                    denoiser_evaluations=evaluations,
                    denoiser_s=denoiser_s,
                    guide_s=guide_s,
                    guide_calls=cfg.guide_steps if guided else 0,
                    guidance_mode=cfg.guidance_mode,
                    ddim_injection=cfg.resolved_ddim_injection if guided else "recompute",
                )
            )
        p = p.clamp(-1, 1)
        if guide is not None:
            guide._space_evaluation, guide._space_factor = None, 1.0
            guide.guidance_progress = 1.0
            guide.goal_weight = cfg.goal_weight_end
            for _ in range(cfg.refinement_steps):
                began = now()
                p, z = guide.refine(p, z, cfg)
                statistics.append(
                    dict(
                        stage="final_refinement",
                        guided=True,
                        denoiser_evaluations=0,
                        guide_s=now() - began,
                        guide_calls=1,
                    )
                )
        if trace is not None:
            trace.capture("final_clean", p, z, clean_semantics="sampler_output")
        return JointSampleResult(p.detach(), z.detach(), statistics)
