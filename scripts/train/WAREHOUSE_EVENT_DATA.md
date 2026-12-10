# Warehouse via-point training data

The event loader evaluates the original P21 trajectory at a sampled phase. Each motion retains its complete
set of controls and the terminal joint state remains a training target. The input conditions have no parking target.

## Prepare and inspect

Run from the MPD checkout with the existing MPD Python and its dependencies.

```bash
source set_env_variables.sh
python -m scripts.train.prepare_warehouse_events prepare --output logs/warehouse-event-data/v1
python -m scripts.train.prepare_warehouse_events inspect --dataset logs/warehouse-event-data/v1
```

The preparation script reads the trusted legacy P21 pickle, its original HDF5 task IDs, the Multiworld snapshot,
and the existing frozen prior. Choose a new output directory for each preparation. The output contains a compact
memory-mapped copy of the static controls and a split index. Multiworld loads the existing tensor cache when the
cache contract matches. Otherwise it reads the original shards. Preparation does not rebuild the old caches or
write into the source directories.

Static forward and reverse rows are grouped by `source_row // 2` and assigned with the same family split rule
as Multiworld. Preparation checks the identity and split of every shared family. The earlier static MPD checkpoint
was trained on the original static corpus. Use independent tasks for evaluation of generalization from that
checkpoint.

## Train with the generated batches

```python
from mpd.datasets.warehouse_event_dataset import make_event_loader

root = "logs/warehouse-event-data/v1"
static = make_event_loader(root, "static", batch_size=64)
joint = make_event_loader(root, "multiworld", batch_size=64)

static.sampler.set_epoch(0)
joint.sampler.set_epoch(0)
spatial_batch = next(iter(static))
joint_batch = next(iter(joint))
```

Call `loader.sampler.set_epoch(epoch)` once at the start of each training epoch. Static samples each original
training trajectory once per epoch. Multiworld samples one world per training family per epoch. The default
terminal probability is 0.30. Early (0 to 0.25), middle (0.25 to 0.85) and late (0.85 to 1) events account for
10%, 50% and 10% of all training draws in expectation. Each bin uses uniform sampling. Overriding
`terminal_probability` divides the remaining draws between the three bins in a 1:5:1 ratio.
Validation and test each evaluate phases 1.0, 0.10, 0.35, 0.55, 0.75, 0.90, 0.95 and 0.99 for every trajectory.
Set `include_world=True` on the Multiworld loader if the model consumes world features. The loader defaults to
single-process decoding. Set `num_workers` to parallelize batch decoding where PyTorch worker IPC is available.

| Batch key | Contents |
| --- | --- |
| `p` | `[B,16,7]` clean spatial target in frozen MPD control-point coordinates |
| `spatial_condition` | Normalized `q_start` and `event_position`, flattened `event_rotation`, `event_phase`, `event_is_terminal` and `event_pose_mask` |
| `z` | Multiworld `[B,6]` clean tau_r target with snapshot normalization |
| `joint_condition` | Multiworld spatial event fields with `q_start` in control-point coordinates, `event_twist` and `event_twist_mask` |
| `labels` | Physical values for diagnostics. These include achieved event pose, endpoint, original goal pose, event joint state, family ID, and sample index. Multiworld also includes twist, event time, total duration and time remaining. |

Event poses are in `panda_link0` at `panda_hand`. Twist order is XYZ linear velocity in m/s followed by XYZ
angular velocity in rad/s. The two entries of each mask represent position and rotation, or linear and angular
velocity. Both entries are true for observed labels. A terminal event has an observed zero twist. The static loader
has no physical twist or timing target. Use only the condition dictionaries as network inputs. In particular
`labels.q_end` and `labels.source_goal_pose` are diagnostics for interior samples. Static sample indices identify
rows in the HDF5. Multiworld sample indices are relative to the selected snapshot split.

## Relabel Multiworld with optional physical time

From the v1 dataset run the following command once to publish the v2 view.

```bash
python -m scripts.train.prepare_warehouse_events relabel-time \
  --dataset logs/warehouse-event-data/v1 --output logs/warehouse-event-data/v2
```

Each new training epoch samples a world and phase per training family. The sampler supplies
physical event time to 40% of the events (rounded to the nearest sample), stratified by terminal
and interior phase. The remaining 60% receive two zeros. Evaluation uses a deterministic mask
over the fixed phase bank. Labels are decoded at the sampled phase from the original splines.

The v2 manifest stores two scalar twist scales fitted to the interior events of one full
family-balanced training epoch. Linear and angular XYZ components are divided by their
respective per-component RMS. Time is measured in seconds from trajectory start.
The last two JD features are `[mask * (log1p(seconds) - mean) / std, mask]`.
Time statistics include terminal and interior training events. Physical labels remain available
under `labels`. The checkpoint embeds the manifest for inference and checks its statistics on resume.

### Export data at the Panda fingertip TCP

```bash
python -m scripts.train.export_warehouse_fingertip_dataset \
  --dataset logs/warehouse-event-data/v2 --output logs/warehouse-event-data/v2-fingertip
```

The export copies every static trajectory, the original splits, and the complete Multiworld
training tensors and snapshot. The virtual TCP lies on the symmetric hand centerline at the
distal plane of the finger collision meshes. Use `--offset-xyz X Y Z` to provide a measured
offset in the hand frame, in metres. The export keeps the hand axes for pose labels and
stores terminal TCP poses in static row order and Multiworld snapshot order.
The loader computes interior positions, tangents and linear velocities at the virtual TCP
for the sampled phases. It uses TCP position and twist scales fitted on the training splits.

To train a static prior on this export without orientation, use
`python -m scripts.train.train_warehouse_event_static_position --output <run-dir>`.
Its event branch consumes `[p_TCP, s_v]`. Add `--tangent` for `[p_TCP, s_v, d_TCP]`.
Use separate output directories for the two variants. The default budget is 3,000,000
optimizer steps. Pass `--checkpoint-every 50000 --archive-checkpoints` to keep numbered
checkpoints in `old/`.

### Cache Multiworld event data

```bash
python -m scripts.train.cache_warehouse_events --dataset logs/warehouse-event-data/v2
```

The cache stores full validation labels for the eight fixed phases. The loader applies the
seeded time mask after reading those labels. For each training trajectory, the cache stores
decoded controls, the cumulative time grid and the timing density parameters in float64.
Training continues to sample phases each epoch and computes FK and twist at each sampled phase.

JD discovers the cache when the loader starts, including on resume from existing checkpoints.
Use `--no-event-cache` to compare with online decoding.

## Train the event-conditioned planners

Activate the MPD environment, enter the repository root, and use the prepared event directory from above.

```bash
conda activate mpd-splines-public
source set_env_variables.sh
python -m scripts.train.train_warehouse_event_static \
  --dataset logs/warehouse-event-data/v1 --output logs/warehouse-event-static --device cuda:0
python -m scripts.train.train_warehouse_event_jd \
  --dataset logs/warehouse-event-data/v2 --output logs/warehouse-event-jd --device cuda:0 \
  --spatial-checkpoint logs/warehouse-event-static/last.pt
```

| Stage | Context | Denoising target | Default optimizer steps |
| --- | --- | --- | --- |
| Static MPD | Two ReLU MLPs encode `q0[7]` and `[R_v, p_v, s_v][13]` to 128 each. A third MLP maps their 256 concatenated features to 128. | Spatial epsilon on 16 free 7-D controls | 3,000,000 at batch 512 and LR 3e-4 |
| JD Route B KIN | One Mish MLP encodes `[q0, p_v, R_v, s_v, v_v_norm, omega_v_norm, time_norm_masked, mask][28]` to 128. | Frozen spatial epsilon plus a learned residual, and six timing epsilon values in tau_r coordinates | 300,000 at batch 64 with four accumulation steps and LR 1e-4 |

Static trains from random initialization. JD freezes the trained event-static EMA and initializes its
trainable layers from scratch, including the original zero-initialized spatial residual head.
The first 1,000 JD updates train with timing loss alone. Both stages use the same 100-step cosine schedule.
The scalar phase is the normalized spline parameter. Rotation uses nine row-major entries and twist is expressed in the base frame. Conditions contain only the fields listed in the table.

JD defaults to the v2 dataset. Use an explicit v1 dataset path to reproduce or resume a 26-D run.
Each entry point writes its own `last.pt` and `metrics.jsonl`. The JD checkpoint includes the frozen spatial
network. To continue an interrupted run, use the same entry point, dataset, output directory and training
settings with `--resume`; omit `--spatial-checkpoint` on JD resume. Use `--max-steps` for a cumulative
optimizer-step budget, `--num-workers` for CPU event decoding, and `--validation-batches` to bound the
otherwise full validation pass through the fixed phase bank.

### Static tangent comparison

```bash
python -m scripts.train.train_warehouse_event_static_tangent \
  --dataset logs/warehouse-event-data/v1 --output logs/warehouse-event-static-tangent \
  --device cuda:0 --checkpoint-every 50000 --archive-checkpoints
```

This entry uses the baseline static splits, phase sampler and P21 targets. The event MLP consumes
`[rotation(9), position(3), phase(1), tangent(3)]`. The tangent is the base-frame derivative of
the hand origin position with respect to increasing spline phase, normalized to unit length.
Terminal events and derivatives of magnitude at most 1e-6 metres per unit phase use a zero vector.
The default training run starts from scratch and exposes every defined tangent. Optional
`--tangent-dropout 0.2` hides direction for 20% of training samples in expectation.
To branch from existing static EMA weights, add
`--spatial-checkpoint logs/warehouse-event-static/old/850000step.pt` on the first run.
The new input columns start at zero, with a fresh optimizer and step counter. Use `--resume`
with the tangent output directory and the same training settings on subsequent runs.

### Train JD with the tangent prior

```bash
python -m scripts.train.train_warehouse_event_jd \
  --dataset logs/warehouse-event-data/v2 \
  --spatial-checkpoint logs/warehouse-event-static-tangent/last.pt \
  --output logs/warehouse-event-jd-tangent --device cuda:0 \
  --max-steps 800000 --checkpoint-every 5000 --validation-batches 64
```

JD detects the tangent checkpoint, freezes its EMA spatial network, and derives the prior's
unit tangent from the existing event linear velocity condition. At terminal phase it passes
the zero vector. This run uses its own checkpoint version and output directory. Resume it
with the same command, replacing `--spatial-checkpoint ...` with `--resume`.
`--validation-batches 64` limits training-time validation to the deterministic first 64
batches; remove that option for validation over the complete phase bank.

### Train new linear-tangent JD models with 10-D or 16-D timing

```bash
python -m scripts.train.export_warehouse_event_taur --timing-dim 10 16
```

The export publishes `v2-taur10` and `v2-taur16` beside the original v2 dataset.
Viapoint labels fit the stored dense `timing/reference_phase` and
`timing/reference_time` curves. The mixed bank keeps its source rows, phases,
and pool assignments. Mixed rows tied to a dense reference use the new fit and
recomputed event velocity and time. The original local-retiming augmentation
stored only its validated six-dimensional clock, so those rows use exact
knot refinement. The export records any shifts across assigned speed bands,
duration clipping, and horizon adjustments in the sidecar manifest.

The spline remains cubic with tied endpoints and a fixed log-density gauge.
The 10-D model splits the two original knot spans on either side, and the
16-D model trisects all five spans. Each exports its own timing normalization
from the original training split and a cached per-trajectory duration bound.
The 6-D training interface continues to use the original labels.

```bash
(
  set -e
  for timing_dim in 10 16; do
    for data_kind in viapoint mixed; do
      bank=()
      if [[ "$data_kind" == mixed ]]; then
        bank=(--event-bank logs/warehouse-event-data/v2-mixed-v1)
      fi
      python -m scripts.train.train_warehouse_event_jd \
        --dataset logs/warehouse-event-data/v2 "${bank[@]}" \
        --spatial-checkpoint logs/warehouse-event-static-tangent/old/3000000step.pt \
        --jd-context linear --timing-dim "$timing_dim" \
        --timing-data "logs/warehouse-event-data/v2-taur${timing_dim}" \
        --output "logs/warehouse-event-jd-taur/${data_kind}-linear-tangent-taur${timing_dim}" \
        --device cuda:0 --max-steps 300000 --validation-batches 64 \
        --checkpoint-every 5000 --archive-checkpoints
    done
  done
)
```

Each run initializes a new JD residual model at step zero and freezes the
static tangent EMA from `--spatial-checkpoint`. Archives go under `old/` in
each output. To resume an interrupted run, use that run's output and timing
arguments, replacing `--spatial-checkpoint ...` with `--resume`.

### Monitor training in TensorBoard

From the repository root in the MPD environment, run the viewer in a separate terminal.

```bash
python -m scripts.train.warehouse_event_tensorboard --logs-root logs
```

Open `http://127.0.0.1:6006`. The viewer follows `metrics.jsonl` files discovered under the
log root and uses their relative directories as run names. To compare specific runs, pass
`--run <training-output>` once per run. The two-run view remains available with
`--static-output` and `--jd-output`. Use `--port` to choose a different local port.
The event files live in the viewer's temporary directory. Restarting the viewer rebuilds the curves
from the training logs. Ctrl+C stops the viewer independently of training.
