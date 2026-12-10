"""Train the Warehouse P21 event-conditioned models on their prepared splits."""
import argparse
import copy
from itertools import islice
import json
import os
from pathlib import Path

import torch

from mpd.datasets.warehouse_event_bank import make_event_bank_loader
from mpd.datasets.warehouse_event_timing import RefittedTimingCollator, WarehouseTimingData
from mpd.datasets.warehouse_event_dataset import (
    DEFAULT_TERMINAL_PROBABILITY, TIMED_VERSION, VERSION, make_event_loader, read_event_manifest,
)
from mpd.datasets.warehouse_joint_dataset import identity
from mpd.models.diffusion_models.jointdual_residual import FrozenResidualDiffusion
from mpd.models.diffusion_models.warehouse_event import (
    EventResidualDenoiser, build_event_spatial, event_context_version, joint_event_task, select_event_task,
)
from mpd.timing_training.trainer import _atomic_torch_save
from mpd.parametric_trajectory.tau_r_dimension import TAU_R_DIMS


POSITION_STAGES = ("static_position", "static_position_tangent")
TANGENT_STAGES = ("static_tangent", "static_position_tangent")
STATIC_STAGES = ("static", "static_tangent", *POSITION_STAGES)


def model_version(stage, manifest=None, tangent_prior=False, context="full", timing_dim=6):
    if stage == "jd":
        suffix = "v2" if manifest is None or manifest["version"] == TIMED_VERSION else "v1"
        base = f"warehouse_event_jd_{'tangent_' if tangent_prior else ''}{suffix}"
        version = event_context_version(base, context)
        return version if timing_dim == 6 else f"{version}_taur{timing_dim}"
    return "warehouse_event_" + stage + "_v1"


def dataset_identity(stage, manifest, event_bank=None):
    # Paths in the provenance manifest can change when the same data is moved.
    contract = {k: manifest[k] for k in ("version", "frame", "reference_link", "robot_hashes",
                                         "layout", "prior_normalization")}
    if "tcp" in manifest:
        contract["tcp_offset_m"] = manifest["tcp"]["offset_m"]
    contract["static_namespace"] = manifest["static"]["namespace"]
    contract["static_split_counts"] = manifest["static"]["split_counts"]
    if stage in STATIC_STAGES:
        contract["version"] = VERSION  # The static rows and coordinate system are shared across versions.
    if stage == "jd":
        if manifest["version"] == TIMED_VERSION:
            contract.update(event_normalization=manifest["event_normalization"], time_fraction=manifest["time_fraction"])
        contract["snapshot_identity"] = manifest["multiworld"]["snapshot_identity"]
        contract["z_normalization"] = manifest["z_normalization"]
        if event_bank is not None:
            contract["event_bank"] = event_bank
    return identity(contract)


def make_model(stage, manifest, prior_path=None, restoring=False, tangent_prior=False, context="full", timing_dim=6):
    if stage in STATIC_STAGES:
        if stage in POSITION_STAGES and "tcp" not in manifest:
            raise ValueError("position-only static training requires the fingertip TCP dataset")
        spatial = build_event_spatial(include_tangent=stage in TANGENT_STAGES,
                                      include_rotation=stage not in POSITION_STAGES)
        if prior_path is not None and stage == "static_tangent":
            prior = torch.load(prior_path, map_location="cpu", weights_only=False)
            if prior.get("version") != model_version("static") or prior["dataset_identity"] != dataset_identity("static", manifest):
                raise ValueError("tangent initialization requires a matching baseline event-static checkpoint")
            state = prior["ema"].copy()
            key = "context_model.event._network.0.weight"
            state[key] = torch.nn.functional.pad(state[key], (0, 3))
            spatial.load_state_dict(state, strict=True)
        return spatial
    prior = None
    position_only = context == "tcp_linear"
    if position_only and "tcp" not in manifest:
        raise ValueError("tcp_linear JD requires the fingertip TCP dataset")
    if not restoring:
        prior = torch.load(prior_path, map_location="cpu", weights_only=False)
        stages = POSITION_STAGES if position_only else ("static", "static_tangent")
        baseline_version, tangent_version = map(model_version, stages)
        tangent_prior = prior.get("version") == tangent_version
        if (prior.get("version") not in (baseline_version, tangent_version) or
                prior["dataset_identity"] != dataset_identity("static", manifest)):
            raise ValueError(f"JD requires a matching {baseline_version} or {tangent_version} checkpoint")
    spatial = build_event_spatial(include_tangent=tangent_prior, include_rotation=not position_only)
    if prior is not None:
        spatial.load_state_dict(prior["ema"], strict=True)
    denoiser = EventResidualDenoiser(spatial, manifest["prior_normalization"],
                                     timed=manifest["version"] == TIMED_VERSION, context=context, timing_dim=timing_dim)
    return FrozenResidualDiffusion(denoiser, num_diffusion_steps=100)


def batch_loss(stage, model, batch, device, warmup=False, tangent_dropout=0.):
    p = batch["p"].to(device)
    if stage in STATIC_STAGES:
        fields = batch["spatial_condition"]
        keys = ("q_start", "event_position", "event_phase")
        if stage not in POSITION_STAGES:
            keys += ("event_rotation",)
        context = {key: fields[key].to(device) for key in keys}
        if stage in TANGENT_STAGES:
            direction = fields["event_tangent"].to(device)
            if tangent_dropout:
                keep = torch.rand_like(context["event_phase"]) >= tangent_dropout
                direction = direction * keep
            context["event_tangent"] = direction
        loss, _ = model.loss(p, context, {})
        return loss, {"p": loss.detach()}
    context = model.denoiser.event_context
    task = (select_event_task(batch["task"], context) if "task" in batch
            else joint_event_task(batch["joint_condition"], timed=model.denoiser.timed, context=context))
    task = task.to(device)
    return model.training_loss(dict(p=p, z=batch["z"].to(device), task=task), loss_weight_p=0. if warmup else 1.)


@torch.no_grad()
def validate(stage, model, loader, args, device):
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.default_generator.manual_seed(args.seed + 1)
        if devices:
            with torch.cuda.device(devices[0]):
                torch.cuda.manual_seed(args.seed + 1)
        totals, count = {}, 0
        for batch in islice(loader, args.validation_batches):
            loss, metrics = batch_loss(stage, model, batch, device)
            size = len(batch["p"])
            for key, value in dict(loss=loss, **metrics).items():
                totals[key] = totals.get(key, 0.) + float(value) * size
            count += size
        if not count:
            raise ValueError("empty validation split")
        return {f"val_{key}": value / count for key, value in totals.items()}


def epoch_batches(loader, microbatches_seen):
    epoch, skip = divmod(microbatches_seen, len(loader))
    while True:
        loader.sampler.set_epoch(epoch, offset=skip * loader.batch_size)
        yield from loader
        epoch, skip = epoch + 1, 0


@torch.no_grad()
def update_ema(stage, ema, model, step):
    if stage in STATIC_STAGES and (step - 1) % 10:
        return
    decay = .999 if stage == "jd" else (.995 if step > 1000 else 0.)
    for target, parameter in zip(ema.parameters(), model.parameters()):
        # A fresh EMA already contains the exact frozen prior.
        if parameter.requires_grad:
            if decay:
                target.lerp_(parameter, 1 - decay)
            else:
                target.copy_(parameter)


def train(stage, args):
    source = "static" if stage in STATIC_STAGES else "multiworld"
    device = torch.device(args.device)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    path = args.output / "last.pt"
    config = {key: val for key, val in vars(args).items() if key not in
              ("resume", "max_steps", "output", "device", "dataset", "spatial_checkpoint",
               "num_workers", "validation_batches", "validate_every", "checkpoint_every", "archive_checkpoints",
               "log_every", "no_event_cache", "event_bank", "jd_context", "timing_dim",
               "timing_data")}
    event_bank = getattr(args, "event_bank", None)
    context = getattr(args, "jd_context", "full")
    if context != "full":
        config["jd_context"] = context
    timing_dim = getattr(args, "timing_dim", 6)
    timing_root = getattr(args, "timing_data", None)
    if not args.resume and args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"choose an empty output directory or use --resume: {args.output}")
    previous = torch.load(path, map_location="cpu", weights_only=False) if args.resume else None
    if previous is not None and previous["config"] != config:
        raise ValueError("resume stage or training settings differ from checkpoint")
    timing_data = None
    if timing_dim != 6:
        timing_data = WarehouseTimingData(timing_root, read_event_manifest(args.dataset))
        if timing_data.dim != timing_dim:
            raise ValueError("timing data dimension differs from --timing-dim")
    args.output.mkdir(parents=True, exist_ok=True)
    use_cache = not getattr(args, "no_event_cache", False)
    options = dict(batch_size=args.batch_size, num_workers=args.num_workers, seed=args.seed,
                   terminal_probability=args.terminal_probability, pin_memory=device.type == "cuda",
                   include_tangent=stage in TANGENT_STAGES, use_event_cache=use_cache and timing_data is None)
    if event_bank is not None:
        source_manifest = read_event_manifest(args.dataset)
        loader = make_event_bank_loader(event_bank, source_manifest, batch_size=args.batch_size,
                                        num_workers=args.num_workers, seed=args.seed,
                                        pin_memory=device.type == "cuda", timing_data=timing_data)
    else:
        loader = make_event_loader(args.dataset, source, **options)
    if not len(loader):
        raise ValueError("empty training split")
    manifest = loader.dataset.manifest
    bank_id = loader.dataset.identity if event_bank is not None else None
    base_dataset_id = dataset_identity(stage, manifest, bank_id)
    dataset_id = base_dataset_id
    if timing_data is not None:
        dataset_id = identity(dict(dataset=base_dataset_id, timing_data=timing_data.identity))
        if event_bank is None:
            loader.collate_fn = RefittedTimingCollator(loader.collate_fn, timing_data, "train", len(loader.dataset),
                                                       use_minimum=use_cache)
    tangent_prior = (stage == "jd" and previous is not None
                     and previous["version"] == model_version("jd", manifest, True, context, timing_dim))
    if previous and (previous["version"] != model_version(stage, manifest, tangent_prior, context, timing_dim)
                     or previous["dataset_identity"] != dataset_id):
        raise ValueError("resume dataset differs from checkpoint")
    model = make_model(stage, manifest, getattr(args, "spatial_checkpoint", None),
                       restoring=previous is not None, tangent_prior=tangent_prior,
                       context=context, timing_dim=timing_dim).to(device)
    tangent_prior = stage == "jd" and model.denoiser.prior.context_model.include_tangent
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr,
                                  weight_decay=.01 if stage in STATIC_STAGES else .0001)
    start = 0
    if previous:
        model.load_state_dict(previous["model"])
        ema.load_state_dict(previous["ema"])
        optimizer.load_state_dict(previous["optimizer"])
        start = previous["step"]
        torch.set_rng_state(previous["rng"])
        if device.type == "cuda" and previous["cuda_rng"] is not None:
            torch.cuda.set_rng_state(previous["cuda_rng"], device=device)
    del previous
    if args.max_steps <= start:
        raise ValueError("max-steps must exceed checkpoint step")
    if args.resume and args.archive_checkpoints:
        archive = args.output / "old" / f"{start}step.pt"
        archive.parent.mkdir(exist_ok=True)
        if not archive.exists():
            # Recover the archive if the previous run stopped just after saving last.pt.
            os.link(path, archive)
    validation = make_event_loader(args.dataset, source, "validation", **options)
    if timing_data is not None:
        validation.collate_fn = RefittedTimingCollator(validation.collate_fn, timing_data, "validation",
                                                       len(validation.dataset), use_minimum=use_cache)
    if stage == "jd":
        refitted_mode = "online with cached Tmin" if timing_data is not None and use_cache else "online"
        train_mode = ("offline bank" if bank_id is not None else
                      "cache" if loader.dataset.event_cache else refitted_mode)
        val_mode = "cache" if validation.dataset.event_cache else refitted_mode
        print(f"Multiworld events: train={train_mode}, validation={val_mode}, context={context}, "
              f"tau_r={timing_dim}, start_step={start}", flush=True)
    batches = epoch_batches(loader, start * args.accumulate_steps)
    for step in range(start + 1, args.max_steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        warmup = stage == "jd" and step <= args.timing_warmup_steps
        if stage == "jd":
            model.denoiser.spatial_head.requires_grad_(not warmup)
        totals = {}
        for _ in range(args.accumulate_steps):
            loss, metrics = batch_loss(stage, model, next(batches), device, warmup,
                                       tangent_dropout=getattr(args, "tangent_dropout", 0.))
            if not torch.isfinite(loss):
                raise ValueError(f"nonfinite loss at step {step}")
            (loss / args.accumulate_steps).backward()
            for key, value in dict(loss=loss.detach(), **metrics).items():
                totals[key] = totals.get(key, 0.) + float(value) / args.accumulate_steps
        if stage == "jd":
            torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
        optimizer.step()
        last_step = step == args.max_steps
        update_ema(stage, ema, model, step)
        if step % args.validate_every == 0 or last_step:
            totals.update(validate(stage, ema, validation, args, device))
        if last_step or step % args.log_every == 0 or step % args.validate_every == 0:
            record = json.dumps(dict(step=step, **totals), allow_nan=False)
            print(record, flush=True)
            with (args.output / "metrics.jsonl").open("a") as handle:
                handle.write(record + "\n")
        if last_step or step % args.checkpoint_every == 0:
            archive = None
            if args.archive_checkpoints:
                archive = args.output / "old" / f"{step}step.pt"
                archive.parent.mkdir(exist_ok=True)
                if archive.exists():
                    raise FileExistsError(f"checkpoint archive already exists: {archive}")
            _atomic_torch_save(dict(version=model_version(stage, manifest, tangent_prior, context, timing_dim), step=step, config=config,
                                    **({"timing_data_identity": timing_data.identity,
                                        "timing": dict(dim=timing_dim, knots=timing_data.manifest["knots"],
                                                       normalization=timing_data.normalization)} if timing_data else {}),
                                    **({"event_bank_identity": bank_id} if bank_id is not None else {}),
                                    dataset_identity=dataset_id, manifest=manifest, model=model.state_dict(),
                                    ema=ema.state_dict(), optimizer=optimizer.state_dict(), rng=torch.get_rng_state(),
                                    cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None), path)
            if archive is not None:
                # Each atomic replacement of last.pt leaves previous archive links intact.
                os.link(path, archive)
    return path


def main(stage, *, fingertip_jd=False):
    static = stage in STATIC_STAGES
    dataset_name = "v2-fingertip" if stage in POSITION_STAGES or fingertip_jd else ("v1" if static else "v2")
    parser = argparse.ArgumentParser(description=f"Train Warehouse event-conditioned {stage} from scratch")
    parser.add_argument("--dataset", type=Path, default=Path("logs/warehouse-event-data") / dataset_name)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=512 if static else 64)
    parser.add_argument("--accumulate-steps", type=int, default=1 if static else 4)
    parser.add_argument("--max-steps", type=int, default=3000000 if static else 300000)
    parser.add_argument("--lr", type=float, default=.0003 if static else .0001)
    parser.add_argument("--seed", type=int, default=0 if static else 1726484688)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--terminal-probability", type=float, default=DEFAULT_TERMINAL_PROBABILITY,
                        help="terminal fraction for the online sampler")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--validate-every", type=int, default=25000 if static else 1000)
    parser.add_argument("--validation-batches", type=int, help="limit the deterministic validation phase-bank pass")
    parser.add_argument("--checkpoint-every", type=int, default=50000 if static else 1000)
    parser.add_argument("--archive-checkpoints", action="store_true",
                        help="keep each saved checkpoint as old/<step>step.pt")
    parser.add_argument("--resume", action="store_true", help="continue last.pt in the same output directory")
    if stage == "static_position":
        parser.add_argument("--tangent", action="store_true", help="also condition on the unit TCP tangent")
    if stage == "static_tangent":
        parser.add_argument("--spatial-checkpoint", type=Path, help="initialize from baseline static EMA, starting at step zero")
        parser.add_argument("--tangent-dropout", type=float, default=0., help="probability of hiding direction during training")
    if not static:
        bank = Path("logs/warehouse-event-data/v2-fingertip-mixed-v1") if fingertip_jd else None
        parser.add_argument("--event-bank", type=Path, default=bank, help="read a frozen offline event bank for training")
        if fingertip_jd:
            parser.set_defaults(jd_context="tcp_linear")
        else:
            parser.add_argument("--jd-context", choices=("full", "linear"), default="full",
                                help="linear drops event time, its mask and angular velocity")
        parser.add_argument("--no-event-cache", action="store_true", help="compute all event labels online")
        parser.add_argument("--spatial-checkpoint", type=Path, help="trained event-static checkpoint (EMA weights)")
        parser.add_argument("--timing-warmup-steps", type=int, default=1000)
        parser.add_argument("--timing-dim", type=int, choices=TAU_R_DIMS, default=6)
        parser.add_argument("--timing-data", type=Path, help="exported timing targets for dimensions 10 and 16")
    args = parser.parse_args()
    if stage == "static_position" and args.tangent:
        stage = "static_position_tangent"
    if min(args.batch_size, args.accumulate_steps, args.max_steps, args.log_every,
           args.validate_every, args.checkpoint_every) < 1 or args.lr <= 0 or args.num_workers < 0:
        parser.error("step counts, batch size and lr must be positive and num-workers nonnegative")
    if args.validation_batches is not None and args.validation_batches < 1:
        parser.error("validation-batches must be positive")
    if stage == "static_tangent" and (not 0 <= args.tangent_dropout <= 1 or (args.resume and args.spatial_checkpoint)):
        parser.error("use tangent-dropout in [0, 1] and choose either resume or initialization")
    if not static:
        if args.timing_warmup_steps < 0 or bool(args.spatial_checkpoint) == args.resume:
            parser.error("choose --spatial-checkpoint or --resume and a nonnegative timing-warmup-steps")
        if (args.timing_dim != 6) != (args.timing_data is not None):
            parser.error("dimensions 10 and 16 require --timing-data")
    print(train(stage, args), flush=True)
