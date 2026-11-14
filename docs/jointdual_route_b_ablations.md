# Route B 网络消融：c / τr

实现版本：`route_b_ablation_v1`。这是独立的可选网络版本；原
`route_b_v1`、JointDual `v1/v2`、原配置文件与旧 checkpoint 加载行为保持不变。
这里只实现网络及训练/推理接入，没有运行正式训练或场景成功率评估。

## 配置与网络

14 个配置位于 `scripts/train/cfgs/`，命名为：

`jointdual_route_b_ablation_{b,c,d,t0,t1,t2,t3}_{c,tau_r}.yaml`

| 实验 | 空间主干中的 WORLD | 时间头 | 时间额外读取 WORLD | 可训练参数 |
|---|---|---|---|---:|
| B | B1 → B2 → B3 → W | 原展平 MLP | 无，共享空间表示 | 919,181 |
| C | B1 → W → B2 → B3 | 原展平 MLP | 无，共享空间表示 | 919,181 |
| D | W → B1 → B2 → B3 | 原展平 MLP | 无，共享空间表示 | 919,181 |
| T0 | 无 WORLD（jd_kin） | 6 query | 无 | 589,448 |
| T1 | Mid，与 C 相同 | 6 query | 无，共享空间表示 | 775,944 |
| T2 | 无直接空间 WORLD | 6 query | 独立 Wz | 775,944 |
| T3 | Mid，独立 Wp | 6 query | 独立 Wz | 941,704 |

参数量按默认 width/world_width=128、3 个空间 block、4 个 attention heads
计算，不含冻结 prior；c 与 τr 参数量相同。配置继承原 Route B 训练配方，
包括 1,000 步 timing warmup；默认 max_steps 仍为基础配置的 30,000，
正式 300k 对照需显式设置 `--max-steps 300000`。

## 时间 query 与信息流

保留原 `z6 → hz` 广播、空间输入、空间输出头以及冻结 prior。
新时间头只替换展平 MLP，采用 pre-LN cross-attention 和 FFN：

```text
z_j + 参数身份 + 类型 + 有效样条基函数编码 + step/task/hz
    → 6 个 query 读取 16 个空间特征
    → [T2/T3: 独立 WORLD attention + FFN]
    → 每个 query 输出一个 epsilon_z 分量
```

- c：6 个系数 query；基函数编码包含两端重复系数的有效支撑。
- τr：1 个全局 τ query、5 个 shape query。τ 是相对可行时长余量参数，
  不是直接的总时长；解码器保持原行为。
- 样条基函数在空间 token 的 spline-order 相位坐标上采样作为位置描述。
  空间 token 仍是控制点特征，不把它们当成轨迹采样点或物理执行时刻。
- 所有 query 可读取全部空间 token，不使用硬局部 mask。
- T2 的 WORLD 更新后 query 不回写空间特征。单次 forward 中改变 WORLD
  不影响空间 epsilon，但多步采样时 z 仍可通过下一步的原有广播间接影响空间。
- T3 共享 world encoder 和一次 condition-dropout 决策；Wp、Wz 的 attention、
  FFN 与门控参数独立。时间 query 也会读取已经过 Wp 的空间特征。
- 两个 WORLD 模块沿用零初始化门控；空间 residual 输出仍零初始化。
- “空间分支保持不变”指结构与接口，时间损失仍会更新共享空间主干。

## 接口与 checkpoint 隔离

输入仍为 `P: [B,16,7]`、`z: [B,6]`、扩散步、`task: [B,19]`，
WORLD 可传原始 features/mask/state 或 `encoded_world` 缓存。
输出仍为 `(epsilon_P: [B,16,7], epsilon_z: [B,6])`；空间输出仍包含 prior epsilon。
`encode_world`、`spatial_only`、KNOWN/EMPTY/NULL 语义均保持不变。

每份新配置同时固定 `model.experiment`、`model.representation` 和顶层 representation。
加载时校验表示一致；state_dict 含实验/表示身份，拒绝 B/C/D 等同形状网络间
误装权重。resume/warm-start 继续要求原 Route B 严格架构契约，不支持跨消融续训。
每个实验使用独立 output-dir；同一目录已有 checkpoint 时沿用训练器的拒绝覆盖规则。

## 启动示例

在仓库根目录、已有 MPD Python 环境下执行；替换 snapshot 路径：

```bash
python -m scripts.train.train_jointdual \
  --config scripts/train/cfgs/jointdual_route_b_ablation_c_tau_r.yaml \
  --snapshot /path/to/snapshot.json \
  --output-dir data_trained_models/ablation_c_tau_r_seed1726484688 \
  --max-steps 300000
```

例如 T2/c 选 `jointdual_route_b_ablation_t2_c.yaml`，输出目录相应改成
`ablation_t2_c_seed1726484688`。推理继续使用原 `load_joint_checkpoint` 及采样接口。
这些配置沿用基础 prior_path；运行前应使用与对照一致的 frozen prior 和数据。

## 验证

`tests/test_jointdual_ablations.py` 包含 31 项 CPU 测试：

- 全部 14 个配置的前向形状、反向梯度、冻结 prior 与 checkpoint 往返。
- 打开 WORLD 门控与空间输出权重后，验证 T2 的直接空间通路隔离、WORLD
  置换不变性、缓存等价及 EMPTY/NULL 忽略障碍特征。
- B 与旧 Late 的相同权重输出逐位一致；B/C/D 的参数量与执行顺序。
- 跨实验、跨表示错误加载的拒绝。
- 全部 14 个配置的一步 warmup、联合训练、验证、保存和 resume；连续训练
  与续训的模型/EMA 权重逐位一致，并拒绝跨实验 resume。

相关旧训练、Route B 契约、训练工具和推理测试也通过；可复现命令：

```bash
python -m pytest -q tests/test_jointdual_ablations.py \
  tests/test_jointdual_route_b_contracts.py tests/test_jointdual_training.py \
  tests/test_jointdual_training_tools.py tests/test_jointdual_inference.py
```
