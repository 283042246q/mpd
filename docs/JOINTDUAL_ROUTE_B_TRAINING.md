# Route B 训练实现与使用

实现依据：[架构复核文档](JOINTDUAL_ROUTE_B_IMPLEMENTATION_REVIEW_20261110.md)。
本次实现没有运行训练、推理或网络 forward；执行了不含 forward 的 CPU 契约检查。

## 保持原接口

继续使用 `scripts.train.train_jointdual`、`train_jointdual(...)`、`load_joint_checkpoint(...)`。
现有 v1/v2 配置和 checkpoint 仍走原实现。仅设置
`model.architecture_version: route_b_v1` 时使用新架构。
`variant` 仍是 `jd_kin/jd_world`，`representation` 仍是 `c/tau_r`。
网络仍接收 P16、z6、task19，返回两块 epsilon；`encode_world` 与现有 sampler 相同。
现有 runtime 的 task 编码和 codec 从 checkpoint normalization 读取坐标，故无需新增调用参数。
接口适配已完成，实际 runtime 兼容性仍需后续端到端验证，不能把契约检查视为规划验证。

## 本机路径核对

以下命令已替换为本机路径，并显式指定已安装依赖的 `mpd-splines-public` Python，
无需依赖当前 shell 中的 `python` 或预先激活 conda。每段命令先进入仓库根目录。
只核对文件和配置，未执行导出、训练或推理。

| 用途 | 核对结果 |
|---|---|
| 旧空间模型 | 使用 `scripts/inference/cfgs/config_EnvWarehouse-RobotPanda-runtime.yaml` 指向的 Warehouse 模型；`args.yaml` 和 `checkpoints/ema_model_current.pth` 均存在 |
| 旧空间训练数据 | `data_trajectories/EnvWarehouse-RobotPanda-config_file_v01-joint_joint-one-RRTConnect/args.yaml` 与 `dataset_merged_doubled.hdf5` 均存在 |
| JD 训练数据 | `data_trajectories_spacetime/jointdual-multiworld-snapshot.json` 存在，其引用的 6,498 个数据文件全部存在；沿用当前 KIN-tau_r multi 系列使用的 snapshot |
| 新冻结先验 | `data_trained_models/jointdual_frozen_spatial_prior.pt` 尚不存在，由下面的导出命令生成 |
| 新训练目录 | `data_trained_models/jointdual_route_b/kin_tau_r_multi` 尚不存在，由训练命令创建 |
| 恢复 checkpoint | 上述新训练目录中的 `last.pt` 是后续训练产物；只有生成后才能运行恢复命令 |

仓库的 `data_trained_models`、`data_trajectories`、`data_trajectories_spacetime`
通过符号链接指向 `/home/eric/data/mpd/` 下的数据目录；这里保留已验证有效的仓库入口路径。
旧模型目录中的 `bspline_num_control_points_desired___18` 是训练配置中的期望值，
按现有布局规则调整为完整21点、自由16点；不能因为目录名含18就换成24点模型。

## 准备冻结空间先验

旧 checkpoint 没有完整保存数据归一化参数，所以先导出一个先验 bundle。
使用与 Phase4/5 对应的旧 MPD **完整 EMA 模型文件**，不是 `_state_dict.pth`。
`--model-dir` 应为包含该模型训练 `args.yaml` 的目录。

```bash
cd /home/eric/Projects/MotionPlanningDiffusion/mpd

JD_LEGACY_MODEL_DIR='/home/eric/Projects/MotionPlanningDiffusion/mpd/data_trained_models/launch_train_diffusion_models-v04_2024-09-18_08-12-54/generative_model_class___GaussianDiffusionModel/dataset_subdir___EnvWarehouse-RobotPanda-config_file_v01-joint_joint-one-RRTConnect/dataset_file_merged___dataset_merged_doubled.hdf5/context_ee_goal_pose___True/unet_input_dim___32/unet_dim_mults_option___1/context_q_out_dim___128/context_ee_goal_pose_out_dim___128/context_combined_out_dim___128/bspline_num_control_points_desired___18/parametric_trajectory_class___ParametricTrajectoryBspline/0'
/home/eric/anaconda3/envs/mpd-splines-public/bin/python -m scripts.train.export_jointdual_prior \
  --model-dir "$JD_LEGACY_MODEL_DIR" \
  --checkpoint "$JD_LEGACY_MODEL_DIR/checkpoints/ema_model_current.pth" \
  --output data_trained_models/jointdual_frozen_spatial_prior.pt
```

此命令加载原数据以恢复其实际 `SafeLimitsNormalizer`，可能读取/建立原数据缓存；
不调用规划器或模型 forward。必须保留原训练数据与配套 args，不能用 JD 的关节范围替代旧统计。
当前支持 Panda、degree=5、自由点16/完整点21、起终零速度零加速度、q_start + EE goal 条件。
导出包含旧模型及 context encoder、空间/起点/EE 平移统计、实际 alpha 表指纹、来源模型指纹和机器人指纹。
旋转矩阵沿用旧数据的未归一化形式。

## 选择四种模式

| 模式 | 配置 | 对应输出目录（均位于 `data_trained_models/jointdual_route_b/`） |
|---|---|---|
| KIN + tau_r（优先） | `scripts/train/cfgs/jointdual_route_b_kin_tau_r.yaml` | `kin_tau_r_multi` |
| KIN + c | `scripts/train/cfgs/jointdual_route_b_kin_c.yaml` | `kin_c_multi` |
| WORLD + tau_r | `scripts/train/cfgs/jointdual_route_b_world_tau_r.yaml` | `world_tau_r_multi` |
| WORLD + c | `scripts/train/cfgs/jointdual_route_b_world_c.yaml` | `world_c_multi` |

```bash
cd /home/eric/Projects/MotionPlanningDiffusion/mpd

/home/eric/anaconda3/envs/mpd-splines-public/bin/python -m scripts.train.train_jointdual \
  --config scripts/train/cfgs/jointdual_route_b_kin_tau_r.yaml \
  --snapshot data_trajectories_spacetime/jointdual-multiworld-snapshot.json \
  --output-dir data_trained_models/jointdual_route_b/kin_tau_r_multi
```

上面的启动命令选择 KIN + tau_r。切换模式时，同时替换表中的 `--config` 与 `--output-dir`，避免不同模式共用训练目录。

公共配置中的 `model.prior_path` 默认是以上导出位置，相对路径按运行时工作目录解析。
四种模式各自训练；共用同一个冻结空间先验。保持原 snapshot 格式、family 采样与 tensor cache。
训练空间标签先反归一化成物理点，再变换到旧空间坐标，之后才加噪。
checkpoint 对外 normalization 保存转换后的空间坐标；z 和 EE 统计沿用 snapshot。
超出旧范围的标签不会静默裁剪，记录 `spatial_out_of_range_fraction`（最后一个 microbatch）。

## 架构与训练阶段

```mermaid
flowchart LR
  X[空间 noisy P + task] --> B[冻结旧 MPD + context]
  B --> E[raw epsilon_B]
  X --> J[小型联合 Transformer]
  E --> J
  Z[noisy z + k] --> J
  W[WORLD 条件 可选] --> J
  J --> R[零初始化空间投影]
  J --> T[timing epsilon]
  E --> A[相加得到空间 epsilon]
  R --> A
```

- 默认 width128、3层、4 heads；16个空间 token 保留 spline 位置编码。
- WORLD 使用已有 v2 WorldEncoder 与门控 cross-attention，区分 KNOWN/EMPTY/NULL。
- 完整联合调用中 EMPTY/NULL 也学习空间残差；只有 `spatial_only` 独立诊断调用 bypass。
- 冻结骨干始终 eval/no_grad，不加入 optimizer；EMA 直接复制冻结权重，避免数值漂移。
- 空间与时间共享旧模型实际 alpha 表、同一个 k，但采样独立噪声。
- `training.timing_warmup_steps` 默认1000：只优化 Lz，空间输出层固定为零。
- 随后开放空间输出层，优化 `loss_weight_p * Lp + loss_weight_z * Lz`；旧骨干保持冻结。
- 设置 warmup=0 可直接联合训练。默认30000步只是初始预算，不是验证后的最优值。
- 没有 timing 标签的 S 数据不混入当前联合训练；使用已有包含完整 P/z 标签的 E/D snapshot。
- 没有默认部分解冻、自动阶段3降学习率或新数据生成；如需短期低学习率联合收敛，可沿用原显式 resume LR 覆盖。

## Checkpoint 与恢复

以下命令仅在前面的 KIN + tau_r 训练已生成 `last.pt` 后使用；当前尚无此文件。

沿用原 checkpoint 容器和公共加载函数，由 `architecture_version` 分派。
新 checkpoint 内嵌 prior bundle、全部模型/EMA状态及原有 optimizer/RNG/采样进度，
因此推理加载与 resume 不需要最初导出的 prior 文件仍在原路径。
内嵌模块仍依赖兼容的 Python/仓库类定义；checkpoint 比旧 JD 更大。

```bash
cd /home/eric/Projects/MotionPlanningDiffusion/mpd

/home/eric/anaconda3/envs/mpd-splines-public/bin/python -m scripts.train.train_jointdual \
  --config scripts/train/cfgs/jointdual_route_b_kin_tau_r.yaml \
  --snapshot data_trajectories_spacetime/jointdual-multiworld-snapshot.json \
  --output-dir data_trained_models/jointdual_route_b/kin_tau_r_multi \
  --resume data_trained_models/jointdual_route_b/kin_tau_r_multi/last.pt --max-steps 40000
```

resume 必须保持同一架构、表示、数据/坐标契约和 warmup 阶段边界。
权重 warm-start 只支持新架构间严格相同的模型/归一化配置，并要求 warmup=0，避免把已有非零残差当作零初始化预热。
旧 JD 权重不能通过 `compatible` 模式静默迁入 Route B。

## 验证边界

已运行 `tests/test_jointdual_route_b_contracts.py`：6项通过。
覆盖四模式配置/参数构造、训练模式下先验保持冻结、零初始化、精确 alpha 复用、
checkpoint 内嵌先验加载、表示不匹配拒绝、坐标转换不裁剪、dataset 包装器 pickle、非法统计/alpha 指纹拒绝。
这些检查不调用模型 forward、backward、训练循环或真实 checkpoint 推理。

后续首次获准运行时，应先做极小 batch 的四模式 forward/backward、冻结权重不变、
跨 warmup 边界 resume 与连续训练一致性、真实旧 MPD raw epsilon 对齐，再启动正式训练。
本轮未生成真实先验 bundle、未生成训练 checkpoint，也未验证规划成功率。
