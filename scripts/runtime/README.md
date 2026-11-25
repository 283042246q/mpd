# MPD Warehouse 推理接口

本目录保留原有单次入口 `infer_once.py`，并提供常驻入口
`infer_server.py`。常驻入口在启动时只加载一次 planning task、dataset、
checkpoint、CostGuide 和 DenseValidator；服务进入 `READY` 前还会实际执行
8/16/32/64 四种 dense bucket 的 FK/SDF 路径。

常驻服务启动示例：

```bash
conda run --no-capture-output -n mpd-splines-public \
  python scripts/runtime/infer_server.py \
  --socket /tmp/mpd-runtime/mpd.sock \
  --output-root /tmp/mpd-runtime/results \
  --device cuda:0
```

本地 IPC 使用长度前缀 JSON，一次连接处理一个 `health`、`plan` 或
`shutdown` 操作。`plan` 请求必须携带单调递增的 `request_seq`、
`world_version`、可选 `deadline_unix_ns`，以及原 `infer_once.py` 的 v1
request 对象。轨迹仍以 `result.json + trajectory.npz` 落盘，协议响应只
返回经过服务端约束的输出路径。

命令行健康检查和规划请求：

```bash
python scripts/runtime/infer_client.py \
  --socket /tmp/mpd-runtime/mpd.sock health

python scripts/runtime/infer_client.py \
  --socket /tmp/mpd-runtime/mpd.sock \
  --timeout-sec 30 \
  plan \
  --request tests/data/runtime_cartesian_request.json \
  --request-seq 1 \
  --world-version 0 \
  --deadline-sec 5
```

常驻 planner 不是线程安全对象。服务使用非阻塞单规划锁：已有请求执行时
返回 `BUSY`，不会在服务端形成无界队列；调用方负责 latest-only 合并。

## Phase 4 独立动态入口

Phase 3 的 `infer_server.py`、socket 和协议行为保持不变。动态场景使用独立
入口与独立 socket：

```bash
conda run --no-capture-output -n mpd-splines-public \
  python scripts/runtime/infer_dynamic_server.py \
  --socket /tmp/mpd-dynamic-runtime.sock \
  --output-root /tmp/mpd-dynamic-results \
  --device cuda:0
```

动态 worker 保留启动时构建的静态全局 SDF，并在固定容量张量中叠加已知
动态物体的 local SDF。首版 local SDF 支持 `sphere`、`box` 和沿 local Z
轴的 `capsule`；位姿按恒定线速度预测，orientation 在预测窗口内保持不变。
膨胀可选线性 horizon 或 6x6 constant-velocity covariance。动态规划使用轨迹
时间戳与障碍预测的 fixed timing，最终 DenseCheck 强制完整检查所有候选，
不使用 ranked early-exit 或候选剪枝。

先提交单调递增的世界快照，再引用相同版本规划：

```bash
python scripts/runtime/infer_dynamic_client.py \
  --socket /tmp/mpd-dynamic-runtime.sock \
  update-world --world /tmp/mpd-world.json

python scripts/runtime/infer_dynamic_client.py \
  --socket /tmp/mpd-dynamic-runtime.sock \
  plan \
  --request tests/data/runtime_cartesian_request.json \
  --request-seq 1 \
  --world-version 1 \
  --trajectory-start-unix-ns "$(date +%s%N)" \
  --deadline-sec 2
```

世界快照的最小对象格式如下；`valid_until_unix_ns` 必须覆盖完整 10 s 规划
horizon，否则请求 fail closed：

```json
{
  "world_version": 1,
  "frame_id": "fr3_link0",
  "stamp_unix_ns": 1000000000,
  "valid_until_unix_ns": 12000000000,
  "objects": [
    {
      "id": "box-1",
      "local_sdf": {"type": "box", "size_xyz": [0.20, 0.12, 0.30]},
      "pose": {
        "position": [0.55, 0.0, 0.45],
        "orientation_xyzw": [0.0, 0.0, 0.0, 1.0]
      },
      "linear_velocity": [0.0, 0.08, 0.0],
      "covariance_6x6": [
        0.0001, 0, 0, 0, 0, 0,
        0, 0.0001, 0, 0, 0, 0,
        0, 0, 0.0001, 0, 0, 0,
        0, 0, 0, 0.0004, 0, 0,
        0, 0, 0, 0, 0.0004, 0,
        0, 0, 0, 0, 0, 0.0004
      ],
      "inflation": {"mode": "covariance", "base_m": 0.01}
    }
  ]
}
```

## Phase 5 独立 Space-Time 入口

Phase 4 的 `infer_dynamic_server.py` 和 fixed-timing socket 保持不变。Phase 5
使用独立入口，并通过 `--timing-mode` 选择 scalar、time-only 或 joint 消融：

```bash
conda run --no-capture-output -n mpd-splines-public \
  python scripts/runtime/infer_space_time_server.py \
  --socket /tmp/mpd-space-time-runtime.sock \
  --output-root /tmp/mpd-space-time-results \
  --device cuda:0 \
  --timing-mode phase5_joint
```

该入口返回 trajectory artifact schema v3；`topk_time_from_start[K,H]` 是每个
候选的真实时间数组，`timing_schema_version=1`。旧 schema v2 reader 不应把
变时长轨迹当作共享 10 s 轨迹。Phase 5 worker 首版关闭依赖共享时间表的
cache/pruning，最终候选仍必须由下游 latest-world revalidation 复验。
时长软成本仅为 `C_duration=T/10`，默认权重为 `1.0`；默认 `[6,14] s` 上下限由 timing
更新后的回溯投影强制保证，不再叠加 duration-bound 软惩罚。

不需要 socket/ROS 的单进程入口位于 `scripts/inference/infer_space_time.py`。
它一次加载模型，可用 `--repeats` 连续运行同一请求；省略 `--world` 时只使用
配置中的静态场景，提供 `--world` 时加载一份动态世界快照。也可以把同一
份快照放在 request 顶层的 `dynamic_world` 字段中，使单次实验输入自包含；
`--world` 与 `request.dynamic_world` 不允许同时提供：

```bash
conda run --no-capture-output -n mpd-splines-public \
  python scripts/inference/infer_space_time.py \
  --request tests/data/runtime_cartesian_request.json \
  --output-dir /tmp/mpd-phase5-standalone \
  --device cuda:0 \
  --timing-mode phase5_joint \
  --repeats 1
```

输出包含每次运行的 `run-NNNN/result.json + trajectory.npz`，以及带耗时、
duration、clearance 和有效候选统计的 `summary.json`。`--seed-step 0` 进行固定
seed 重复；设置非零值可生成确定的 seed 序列。

## 单次推理接口

本文说明 `scripts/runtime/infer_once.py` 的用途、输入输出位置、数据格式、调用方式和内部运行流程。

## 1. 接口定位

`infer_once.py` 是 MPD 仓库内的无 ROS 单次推理入口。它负责：

- 读取一个不可变的 JSON 规划请求；
- 在独立 MPD Python/Conda 环境中加载 Warehouse Panda 模型；
- 默认接受 `ee_pose_goal=[x,y,z,qx,qy,qz,qw]`，求解碰撞自由 IK 条件；也可显式接受 `q_pos_goal` 并通过 FK 得到目标；
- 调用一次 `GenerativeOptimizationPlanner.plan_trajectory()`；
- 验证最佳轨迹的形状、有限值、时间轴、起点连续性、关节限位和 MPD 场景碰撞；
- 导出不依赖 pickle、PyTorch 类或 ROS 消息的 `NPZ + JSON` 中性结果。

它不会：

- 发布 ROS 2 topic、service 或 action；
- 向机器人或控制器发送命令；
- 启动 IsaacLab、Isaac Gym、PyBullet GUI、RViz 或轨迹回放；
- 自动生成 `results_single_plan-000.pt`、`inference-report-000.txt`、MP4 或图片；
- 在推理完成后重新读取真实机器人状态或真实场景。

因此，`infer_once.py` 的输出只是“可供上层验收的规划结果”，不是可直接执行的真机命令。

## 2. 相关文件位置

仓库根目录假设为：

```text
/home/eric/MotionPlanningDiffusion/mpd-splines-public
```

运行入口：

```text
scripts/runtime/infer_once.py
```

默认推理配置：

```text
scripts/inference/cfgs/config_EnvWarehouse-RobotPanda-runtime.yaml
```

输入文件位置由 `--request` 指定，输出目录由 `--output-dir` 指定。输入和输出可以放在仓库外，但应使用绝对路径，且运行 MPD 的用户必须拥有相应读写权限。

## 3. 调用方式

使用当前验证过的 MPD 环境：

```bash
conda run --no-capture-output \
  -n mpd-splines-public \
  python /home/eric/Projects/MotionPlanningDiffusion/mpd/scripts/runtime/infer_once.py \
  --request /absolute/path/to/request.json \
  --output-dir /absolute/path/to/request_output \
  --device cuda:0
```

显式指定配置：

```bash
conda run --no-capture-output \
  -n mpd-splines-public \
  python /home/eric/Projects/MotionPlanningDiffusion/mpd/scripts/runtime/infer_once.py \
  --request /absolute/path/to/request.json \
  --output-dir /absolute/path/to/request_output \
  --config /home/eric/Projects/MotionPlanningDiffusion/mpd/scripts/inference/cfgs/config_EnvWarehouse-RobotPanda-runtime.yaml \
  --device cuda:0
```

脚本使用自身位置定位仓库根目录，因此也可以从其他工作目录通过绝对脚本路径调用。

命令行参数：

| 参数 | 必需 | 默认值 | 含义 |
|---|---|---|---|
| `--request` | 是 | 无 | 输入 JSON 文件路径 |
| `--output-dir` | 是 | 无 | 本次请求的输出目录 |
| `--config` | 否 | Warehouse runtime YAML | 推理配置路径 |
| `--device` | 否 | `cuda:0` | PyTorch 设备 |

查看帮助：

```bash
python scripts/runtime/infer_once.py --help
```

## 4. 输入位置和内容

### 4.1 输入位置

输入是 `--request` 指向的单个 UTF-8 JSON 文件。例如：

```text
/tmp/mpd_requests/550e8400-e29b-41d4-a716-446655440000/request.json
```

脚本不会修改或复制该输入文件，但会计算原始文件内容的 SHA-256 并写入 `result.json`。

### 4.2 默认笛卡尔请求

默认目标格式是 `fr3_link0` 下 `fr3_hand` 的位姿，位置单位为 m，四元数采用 ROS `xyzw` 顺序：

```json
{
  "schema_version": 1,
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "joint_names": [
    "fr3_joint1", "fr3_joint2", "fr3_joint3", "fr3_joint4",
    "fr3_joint5", "fr3_joint6", "fr3_joint7"
  ],
  "goal_type": "cartesian",
  "q_pos_start": [0.0, 0.0, 0.0, -1.5, 0.0, 1.5, 0.0],
  "ee_pose_goal": [0.4322543, 0.1637504, 0.6717085, 0.8765521, 0.4711762, 0.0645563, -0.0740393],
  "scene_id": "EnvWarehouseExtraObjectsV00",
  "seed": 12345
}
```

`goal_type` 缺省时默认按笛卡尔模式处理。脚本默认 `ik_candidates=0`，不运行 IK，内部直接令 `q_pos_goal=q_pos_start` 作为旧规划器 API 的兼容占位。将 `ik_candidates` 设为正数时，脚本才会用同一 MPD 运动学模型求解多个 IK 候选，并筛掉超出后端限位、误差过大或在 Warehouse 场景中碰撞的解。当前 checkpoint 的扩散条件实际是 `q_pos_start + ee_pose_goal`，规划优化的真实目标仍是请求中的 `ee_pose_goal`。

### 4.3 可选关节目标请求

```json
{
  "schema_version": 1,
  "request_id": "550e8400-e29b-41d4-a716-446655440001",
  "joint_names": [
    "fr3_joint1", "fr3_joint2", "fr3_joint3", "fr3_joint4",
    "fr3_joint5", "fr3_joint6", "fr3_joint7"
  ],
  "goal_type": "joint",
  "q_pos_start": [0.0, 0.0, 0.0, -1.5, 0.0, 1.5, 0.0],
  "q_pos_goal": [0.2, -0.3, 0.1, -1.8, 0.2, 1.6, 0.1],
  "scene_id": "EnvWarehouseExtraObjectsV00",
  "seed": 12345
}
```

关节模式通过 FK 生成相同格式的目标笛卡尔位姿。为兼容旧请求，没有 `goal_type` 但只包含 `q_pos_goal` 时仍按关节模式处理。`ee_pose_goal` 与 `q_pos_goal` 不允许同时出现。

### 4.4 输入字段

| 字段 | 必需 | 格式/单位 | 规则 |
|---|---|---|---|
| `schema_version` | 是 | 整数 | 当前必须为 `1` |
| `request_id` | 是 | 非空字符串 | 原样写回结果 |
| `joint_names` | 是 | 7 个字符串 | 严格为 `fr3_joint1..7` |
| `q_pos_start` | 是 | `[7]`，rad | 当前真实起点 |
| `goal_type` | 否 | `cartesian` 或 `joint` | 缺省为 `cartesian`；旧 q-only 请求自动识别为 `joint` |
| `ee_pose_goal` | 笛卡尔模式是 | `[x,y,z,qx,qy,qz,qw]` | m + 单位四元数，参考系 `fr3_link0` |
| `q_pos_goal` | 关节模式是 | `[7]`，rad | 通过 FK 定义笛卡尔目标 |
| `ik_candidates` | 否 | 整数 | 笛卡尔模式 IK 候选数，默认 `0`，范围 `0..256`；`0` 表示跳过 IK 并令内部 `q_pos_goal=q_pos_start` |
| `ik_max_iters` | 否 | 整数 | 每个 IK 候选最大迭代数，默认 `300`，范围 `1..2000` |
| `scene_id` | 是 | 字符串 | 必须为 `EnvWarehouseExtraObjectsV00` |
| `seed` | 是 | 整数 | 范围 `[0, 2**32)` |
| `q_vel_start/q_vel_goal` | 否 | `[7]`，rad/s | 默认全零 |
| `q_acc_start/q_acc_goal` | 否 | `[7]`，rad/s² | 默认全零 |
| `robot_model` | 否 | 字符串 | 缺省并固定为 `franka_fr3` |
| `planning_frame` | 否 | 字符串 | 缺省并固定为 `fr3_link0` |
| `joint_state_stamp` | 否 | 任意 JSON | 仅记录 |
| `scene_hash` | 否 | 非空字符串 | 上层场景快照标识 |

所有数值必须有限。笛卡尔四元数范数允许输入误差 ±1%，通过后会归一化。

## 5. 输出位置和内容

### 5.1 输出目录

输出写入 `--output-dir`：

```text
/absolute/path/to/request_output/
  result.json
  trajectory.npz
```

成功时只有上述两个接口文件。脚本不会在该目录创建 `.pt`、文本 inference report、视频或仿真文件。

启动一次请求时，脚本会先删除输出目录中旧的 `trajectory.npz`。发生任何失败时也会再次删除它，防止上层误读上一次请求遗留的轨迹。

文件先写入同目录临时文件，刷新到磁盘后再使用原子重命名替换正式文件。成功路径先完成 `trajectory.npz`，最后写 `result.json`；上层应把成功状态的 `result.json` 视为本次输出完成标志。

### 5.2 `trajectory.npz`

`trajectory.npz` 只在 `result.json.status == "success"` 时存在。

| 数组 | 类型 | 形状 | 单位/含义 |
|---|---|---|---|
| `positions` | `float64` | `[128, 7]` | FR3 关节位置，rad |
| `velocities` | `float64` | `[128, 7]` | FR3 关节速度，rad/s |
| `accelerations` | `float64` | `[128, 7]` | FR3 关节加速度，rad/s² |
| `time_from_start` | `float64` | `[128]` | 从 `0.0` 到 `10.0` 秒，严格递增 |
| `joint_names` | Unicode 字符串 | `[7]` | 与输入完全相同的固定 FR3 关节顺序 |
| `terminal_cartesian_pose_xyzw` | `float64` | `[7]` | 最后时刻 `[x,y,z,qx,qy,qz,qw]`，位置 m，参考系 `fr3_link0` |

读取示例：

```python
import numpy as np

trajectory = np.load("/absolute/path/to/request_output/trajectory.npz")
positions = trajectory["positions"]
velocities = trajectory["velocities"]
accelerations = trajectory["accelerations"]
time_from_start = trajectory["time_from_start"]
joint_names = trajectory["joint_names"].tolist()
terminal_cartesian_pose_xyzw = trajectory["terminal_cartesian_pose_xyzw"]
```

不要让 ROS 侧加载 MPD 的 `.pt`/pickle 文件；ROS adapter 只需读取这个 NPZ 和对应 JSON。

### 5.3 成功的 `result.json`

成功结果的主要结构为：

```text
schema_version
status = "success"
request_id
joint_names
trajectory_file = "trajectory.npz"
request
goal
scene
model
config
mpd_source
trajectory
candidates
best_trajectory_diagnostics
timing
created_unix_time
```

各部分含义：

| 部分 | 内容 |
|---|---|
| `request` | 请求 schema、原始 JSON SHA-256、seed、机器人/坐标系和状态时间戳 |
| `goal` | 输入类型、目标位姿、IK 关节参考；笛卡尔模式的 `ik` 还记录候选数、最大迭代数、有效解数量和 `elapsed_sec` |
| `scene` | 实际加载的场景、上层传入的 scene hash、MPD 场景几何 SHA-256 |
| `model` | 模型目录、训练参数路径及哈希、checkpoint 路径及完整 SHA-256 |
| `config` | 本次 runtime YAML 的绝对路径和 SHA-256 |
| `mpd_source` | MPD Git commit 和工作区是否 dirty |
| `trajectory` | 轨迹点数、持续时间、单位、起点误差、速度/加速度限位利用率 |
| `candidates` | 生成、dense 已检查/未检查、批次数、有效、碰撞和各类关节限位违规候选数量 |
| `best_trajectory_diagnostics` | 选优方法、各指标归一化/权重、末端误差、路径长度和平滑度 |
| `timing` | MPD planner 内部的总推理、生成器和 cost guide 时间 |

`timing.inference_total_sec` 只表示 `plan_trajectory()` 内部推理计时，不包含数据集/模型初始化、checkpoint SHA-256 计算和文件写入时间。若上层需要完整请求延迟，应在启动子进程前后自行计时。

runtime 默认按候选分数排序并分批 dense-check；因此 `dense_complete=false` 时，碰撞、限位违规和有效数量只覆盖 `dense_checked`，不能当作全部 100 条候选的完整统计。论文评测或候选有效率统计应关闭 `dense_validation.ranked_early_exit.enabled`。可执行性关注的是：

- `status == "success"`；
- `candidates.valid > 0`；
- 最佳轨迹已经通过脚本的二次限位和碰撞检查。

### 5.4 失败的 `result.json`

失败时不生成 `trajectory.npz`，只写：

```json
{
  "schema_version": 1,
  "status": "invalid_request",
  "request_id": "如果能够读取则回传",
  "trajectory_file": null,
  "request_sha256": "如果能够读取则记录",
  "error": {
    "type": "RequestValidationError",
    "message": "具体失败原因"
  },
  "created_unix_time": 0.0
}
```

状态和进程退出码：

| `status` | 退出码 | 含义 |
|---|---:|---|
| `success` | `0` | 推理和输出验收成功 |
| `inference_error` | `1` | 未分类的加载、推理或系统异常 |
| `invalid_request` | `2` | JSON、字段、关节、场景或输入状态不符合契约 |
| `invalid_configuration` | `2` | runtime YAML、模型路径、设备或固定配置不符合契约 |
| `no_valid_trajectory` | `3` | MPD 没有产生有效轨迹 |
| `invalid_result` | `4` | 最佳轨迹存在，但输出形状、时间、有限值、起点、限位或碰撞复核失败 |

上层必须同时检查子进程退出码和 `result.json.status`，并确认 `request_id` 与当前请求一致。

## 6. 程序内部运行流程

```text
CLI 参数
  │
  ├─ 解析 --request / --output-dir / --config / --device
  ├─ 创建输出目录并删除旧 trajectory.npz
  │
  ▼
读取 request.json 原始字节
  ├─ JSON 解码
  └─ 计算 request SHA-256
  │
  ▼
请求静态校验
  ├─ schema_version / request_id / seed
  ├─ FR3 joint_names 精确顺序
  ├─ q_pos / q_vel / q_acc 形状和有限值
  └─ robot_model / planning_frame / scene_id
  │
  ▼
加载 runtime YAML
  ├─ 固定 states_file、BSpline、MPD、DDIM
  ├─ 固定 EnvWarehouseExtraObjectsV00
  └─ 固定 100 候选、128 点、10 秒
  │
  ▼
加载训练 args、数据归一化信息、Warehouse、RobotPanda
  └─ 确认 checkpoint 路径存在，但此时还不加载模型权重
  │
  ▼
输入动态校验
  ├─ 起点/终点关节位置限位
  ├─ 起点/终点 MPD 碰撞检测
  └─ 可选边界速度/加速度限位
  │
  ▼
goal_type=cartesian：EE pose → 可配置的多候选 IK 验证；goal_type=joint：q_pos_goal → FK pose
  │
  ▼
构造 GenerativeOptimizationPlanner 并加载 checkpoint
  │
  ▼
plan_trajectory(...)
  ├─ 生成 100 条候选
  ├─ cost guidance
  ├─ 对全部候选计算 weighted_metrics 分数并排序
  ├─ 按固定 GPU 桶 8 → 16 → 32 → 64 进行 128 点 dense 检查
  │   └─ 最后不足一桶时复制 padding，并用 slot mask 排除 padding 结果
  ├─ 首个包含 valid 的批次后停止，否则继续下一批
  └─ 选择全局分数顺序中的第一个 valid 候选作为 q_trajs_pos_best
  │
  ▼
最佳轨迹二次验收
  ├─ 必须存在且形状为 [128, 7]
  ├─ 全部位置/速度/加速度/时间必须有限
  ├─ 时间必须从 0 开始、严格递增并在 10 秒结束
  ├─ 第一点必须与 q_pos_start 在 1e-5 rad 内一致
  ├─ 不得超过 Panda 位置/速度/加速度限制
  └─ 不得在当前 MPD Warehouse 场景中碰撞
  │
  ▼
计算 metrics 和请求/场景/配置/模型/Git 元数据
  │
  ▼
原子写 trajectory.npz
  │
  ▼
原子写 status=success 的 result.json
```

任何一步抛出已分类错误时，程序都会删除 `trajectory.npz`、写失败 `result.json` 并返回非零退出码。

## 7. Runtime YAML 的固定配置

当前专用配置固定：

| 参数 | 值 |
|---|---|
| `start_goal_source` | `states_file`，表示只接受显式状态，不随机采样区域 |
| `env_id_replace` | `EnvWarehouseExtraObjectsV00` |
| `model_selection` | `bspline` |
| `planner_alg` | `mpd` |
| `diffusion_sampling_method` | `ddim` |
| `n_trajectory_samples` | `100` |
| `num_T_pts` | `128` |
| `trajectory_duration` | `10.0 s` |
| `ddim_sampling_timesteps` | `15` |
| `best_trajectory_selection` | `weighted_metrics` |
| `dense_validation.ranked_early_exit.enabled` | `true`（仅 runtime 低延迟路径） |
| `dense_validation.ranked_early_exit.batch_buckets` | `[8, 16, 32, 64]` |
| `dense_validation.ranked_early_exit.preallocate_buffers` | `true` |
| `dense_validation.ranked_early_exit.cuda_graph` | `false`（静态场景下的后续实验开关） |

`infer_once.py` 会主动检查这些固定值。不能通过临时 YAML 静默换成另一机器人、另一场景、另一轨迹长度或另一规划方法而继续使用相同输出契约。

## 8. 与 ROS 2 adapter 的责任边界

ROS 2/physical runtime adapter 在调用前仍需负责：

1. 按名称从最新 `/franka/joint_states` 提取 `fr3_joint1..7`，不能依赖消息数组偶然顺序；
2. 检查状态时间戳新鲜度；
3. 冻结目标、TF、场景和抓取状态快照；
4. 为每个请求创建唯一 `request_id` 和独立输出目录；
5. 在 MPD 独立环境中启动本脚本并检查退出码；
6. 验证 `result.json.request_id` 与当前请求匹配；
7. 推理结束后再次读取机器人和场景，若起点漂移或场景变化则废弃轨迹；
8. 将 NPZ 转换为 `TrajectoryPlanResult` 或 `JointTrajectory` 后，交给 Execution Manager/JTC；
9. 在假硬件、仿真和现场安全门全部通过前，不得发送到真机。

`scene_hash` 和 `joint_state_stamp` 当前只由脚本记录，不会自动连接 ROS 2 或判断实时状态是否变化。这些检查必须由 adapter 在 MPD 子进程前后完成。


但 conda run 不会自动执行仓库的 set_env_variables.sh。因此 adapter 应显式补充需要的变量：

env = os.environ.copy()
env.update(
  {
      "ISAACLAB_ROOT": "/home/eric/IsaacLab_ori",
      "ISAACLAB_CONDA_ENV": "env_isaaclab_ori",
  }
)

command = [
  "/home/eric/anaconda3/bin/conda",
  "run",
  "--no-capture-output",
  "-n",
  "mpd-splines-public",
  "python",
  "/home/eric/Projects/MotionPlanningDiffusion/mpd/scripts/runtime/
  infer_once.py",
    后续参数
]

subprocess.run(
  command,
  cwd="/home/eric/Projects/MotionPlanningDiffusion/mpd",
  env=env,
  timeout=900,
  check=True,
)

## Adapter 推荐结构

ROS adapter：Pixi/ROS 2 Jazzy
      |
      | subprocess + conda run
      v
MPD infer_once：mpd-splines-public
      |
      | NPZ + JSON
      v
ROS adapter 校验并生成 JointTrajectory

不要：

在 ROS adapter 进程内 import MPD
在 ROS adapter 所在 shell 中永久 activate MPD
只换 Python 路径但继承 Pixi 动态库环境

## FR3 关节空间到笛卡尔坐标

`fr3_forward_kinematics.py` 使用与 `infer_once.py` 相同的 MPD 运动学模型，在
CPU 上将 `fr3_joint1..7` 转换为 `fr3_link0` 坐标系下的 `fr3_hand` 位姿。该
工具只做正向运动学，不连接 ROS 2、控制器或真机，也不检查关节限位和碰撞。

直接输入一组关节角（单位 rad）：

```bash
conda run --no-capture-output -n mpd-splines-public \
  python scripts/runtime/fr3_forward_kinematics.py \
  --joints 0.2 -0.3 0.1 -1.8 0.2 1.6 0.1
```

读取 JSON 文件并同时写出 JSON 结果：

```bash
conda run --no-capture-output -n mpd-splines-public \
  python scripts/runtime/fr3_forward_kinematics.py \
  --input /tmp/fr3_joints.json \
  --output /tmp/fr3_pose.json
```

输入文件可以是单组、批量数组或带字段的对象：

```json
{"joint_positions": [0.2, -0.3, 0.1, -1.8, 0.2, 1.6, 0.1]}
```

```json
[
  [0.2, -0.3, 0.1, -1.8, 0.2, 1.6, 0.1],
  [0.0, -0.785398, 0.0, -2.356194, 0.0, 1.570796, 0.785398]
]
```

纯文本文件可使用空格、逗号或换行分隔。也支持标准输入：

```bash
echo '[0.2, -0.3, 0.1, -1.8, 0.2, 1.6, 0.1]' |
  conda run --no-capture-output -n mpd-splines-public \
  python scripts/runtime/fr3_forward_kinematics.py --input -
```

输出包括位置（m）、ROS 顺序四元数 `xyzw`、`wxyz` 四元数、RPY（rad/deg）和
4x4 齐次变换矩阵。无论是否指定 `--output`，结果都会打印到标准输出。

## JointDual 投掷规划

`throw` 在关节轨迹的内部相位指定释放状态。原请求的 `ee_pose_goal` 仍是制动后的停车位姿。
`position` 和 `velocity` 分别是沙包质心在机器人基座坐标系中的米和米每秒三维向量。
`offset_ee` 是夹爪末端坐标系下的质心偏移，省略时使用末端原点。
权重和冻结场景是运行输入。将示例中的权重路径替换为本机的 Route B KIN tau_r checkpoint，
并将 `--case-dir` 指向包含 `request.json` 和 `world.npz` 的场景目录。
下面的目标可作为冻结 Warehouse 任务 `warehouse-0000` 的复现示例。将其存为 `throw.json`。

```json
{
  "phase": 0.56,
  "position": [0.51137, 0.26617, 0.51803],
  "velocity": [0.21837, -0.19905, -0.00667],
  "offset_ee": [0.0, 0.0, 0.06]
}
```

```bash
python -m scripts.runtime.infer_jointdual_throw \
  --joint-checkpoint data_public/data_trained_models/jointdual_route_b/kin_tau_r_multi/step-00300000.pt \
  --case-dir benchmark_results/oracle_routeb_four_env_20261112/warehouse/warehouse-0000 \
  --throw throw.json --output-dir /tmp/jd-throw-0000 --device cuda:0 \
  --candidates 64 --compare
```

位置和速度误差分别除以 `position_tolerance_m` 和 `velocity_tolerance_m_s` 后平方，
再按 `position_weight` 和 `velocity_weight` 加权用于 cost guide。默认容差为
0.03 m、0.15 m/s，默认权重为 0.002、0.006。`--compare` 在同一个 seed 下再运行
一轮零释放权重，使用相同的全程验证、释放容差和候选排序。

`summary.json` 记录最接近目标的可行轨迹或失败诊断。只有同时通过全程验证和释放容差的轨迹才会
导出 `trajectory.npz`。失败诊断中若 `trajectory_valid=false`，误差来自未通过全程验证的候选。
落点用目标释放状态和实际解码释放状态分别计算，假设点质量在重力下自由飞行至水平面
`ground_z_m`（默认 0），忽略空气阻力和飞行途中的物体碰撞。

### 固定释放相位的落点目标

用同一个命令传入下面的 JSON，可以在指定相位直接优化落点到地面目标的水平距离。
`landing_position_xy` 使用机器人基座坐标系，单位为米。例中的目标落点由上面的 `warehouse-0000`
释放位置与速度推算得出。

```json
{
  "mode": "landing",
  "phase": 0.56,
  "landing_position_xy": [0.5821878, 0.2016177],
  "offset_ee": [0.0, 0.0, 0.06],
  "ground_z_m": 0.0,
  "landing_weight": 0.008,
  "landing_scale_m": 0.05
}
```

默认引导项为 `0.008 × (落点距离 / 0.05 m)²`。释放点低于地面时，用地面高度评估落点，
并对低于地面的距离施加同尺度的平方惩罚。候选需通过全程检查且释放点位于地面或地面上方，
按预计落点距离排序。`landing_scale_m` 控制引导尺度，落点作为软目标。
`--compare` 保持相同 seed 与排序规则，并在对照组将落点权重设为零。

### 停车球与落地圆盘

`throwing` 模式默认生成 100 条候选。每条候选有独立的初始释放相位，去噪引导中
同时更新轨迹和相位。下面的 JSON 对应冻结 Warehouse 任务 `warehouse-0000`。

```json
{
  "mode": "throwing",
  "stop_center_xyz": [0.6700165, -0.0918612, 0.1898487],
  "stop_radius_m": 0.03,
  "landing_position_xy": [0.5821878, 0.2016177],
  "landing_radius_m": 0.03,
  "offset_ee": [0.0, 0.0, 0.06],
  "phase_bounds": [0.25, 0.85],
  "phase_distribution": "uniform"
}
```

两个中心和半径均以米为单位，在机器人基座坐标系下定义。网络以停车球心和原请求的参考
方向为条件。默认在停车区域和落地区域内，各自的位置损失为零，超出边界的距离按平方惩罚。验收要求
通过全程检查、停车点位于球内及预计落点位于圆盘内。停车姿态角作为诊断输出。
相位分布可选 `uniform`、偏早的 `early`、偏晚的 `late`、集中在中段的 `center`、偏向两端的 `edges`。
报告包含每条候选的初始与最终相位以及达标候选编号。相位学习率默认为 `0.05`，每次更新幅度最多 `0.025`。

可以给释放球和停车球留出引导余量。在上面的 Warehouse 示例中加入以下字段。

```json
{
  "release_center_xyz": [0.52923, 0.20036, 0.43309],
  "release_radius_m": 0.06,
  "release_margin_m": 0.02,
  "stop_margin_m": 0.01
}
```

引导使用半径为 `radius - margin` 的内球，越出内球的距离按平方惩罚。规划和刚体验收
使用原始外球半径，球心取机器人基座系坐标。释放球约束物体质心，停车球约束机械臂末端。
两个余量默认为零，设定时应小于对应半径。提供释放球时，球心和半径须一并设置。

### 60 任务的五种初始相位对照

从仓库根目录运行。

```bash
python -m scripts.benchmarks.jointdual_throw_phase_distributions \
  --output-dir benchmark_results/jointdual_throw_phase_distributions_60 \
  --device cuda:0
```

脚本按任务运行，每任务比较五种分布，每组 100 条候选。五组共用该任务的 seed、扩散噪声和
相位抽样的均匀分位样本。停车球心取原任务终点，落地圆盘中心取冻结参考轨迹在相位 0.55
的质心状态预测出的落点，两个半径均为 30 mm。所有分布在 [0.25, 0.85] 内抽样和优化。

中断后用同一条命令续跑。输出中的 `manifest.json` 记录任务和权重，`tasks.json` 保存区域定义，
`report.md` 汇总每组成功任务、达标候选和相位变化。每次完成一个任务就更新报告。
使用 `--prepare-only` 可提前生成并检查 60 项任务配置。使用 `--cases 1` 和独立输出目录可做冒烟测试。

### 投掷的 L1 和 L2 刚体验证

使用安装了 PyBullet 的规划环境，从仓库根目录按阶段运行。

```bash
python -m scripts.benchmarks.jointdual_throw_physics l1 \
  --out benchmark_results/jointdual_throw_physics_20261123
python -m scripts.benchmarks.jointdual_throw_physics l2 \
  --out benchmark_results/jointdual_throw_physics_20261123
```

默认加载 Warehouse 已导出的 `throwing` 轨迹。可用 `--plan` 和 `--case` 指定配套的
规划输出目录和冻结场景目录。`--case` 的上级目录还需有 `static_scene.json`。L1 通过关节控制和夹爪摩擦接触回放，记录实际脱手状态与首次接地。
L2 使用同一组输入，分别测试质心偏移、释放延迟、二次阻力、夹爪摩擦及四项联合扰动。
每种扰动默认 16 次，可用 `--trials` 和 `--seed` 设置。输出包括两阶段 Markdown 报告、
JSON 试验记录和 L1 的物体状态时间序列。

### Warehouse 固定停车区与着陆框

`throwing` 可以用 `landing_half_extents_xy` 指定基座坐标系下对齐 XY 轴的着陆框。
半宽以米计，与 `landing_radius_m` 二选一。中心仍由 `landing_position_xy` 给出，
`ground_z_m` 表示着陆承载面的高度。框内落点 cost 为零，框外按到矩形的距离平方惩罚。

```bash
python -m scripts.benchmarks.jointdual_warehouse_throw_groups \
  --out benchmark_results/jointdual_warehouse_throw_groups_20261124 \
  --device cuda:0
```

8 组固定停车球与着陆框共用同一组随机桌面和货架起点。默认每种取物来源抽 2 个无碰撞
IK 起点，每次规划 100 条候选。侧重比较静态空间，场景使用冻结 Warehouse 的静态几何。
`design.json` 记录坐标、IK 筛查和间隙，`report.md` 汇总规划及 36 mm 球体的飞行预检结果。
用 `--prepare-only` 可先生成设计。用 `--warehouse` 和 `--checkpoint` 指定输入路径。

### Warehouse 20 点位的初始释放相位对照

```bash
python -m scripts.benchmarks.jointdual_warehouse_throw_phase_compare \
  --output-dir benchmark_results/jointdual_warehouse_throw_20_phase_20261124 \
  --device cuda:0
```

沿用 `jointdual_warehouse_throw_groups_20261124` 和 `jointdual_warehouse_baskets_ground_20261124`
的冻结点位及四个起点，加入小书架顶面四框和更远的地面两框。
用 `--base-dir` 和 `--basket-dir` 指定这两个设计目录，用 `--warehouse` 指定静态场景目录。每个点位与起点组合运行
`uniform`、`early`、`late`、`center`、`edges`，共 400 次，默认每次 100 条候选。
五组共享 seed 与扩散噪声。L0 记录规划验收，L1 回放规划排序前八条并验证实际碰撞、着陆和停车。

`design.json` 记录坐标和停车 IK 检查，`manifest.json` 锁定实验组合。
`report.md` 汇总分布、点位类别与配对结果。用同一条命令续跑。可加 `--prepare-only` 只生成设计，
或在独立输出目录用 `--target small_shelf_front_mid --start table-01` 跑一个配对。
