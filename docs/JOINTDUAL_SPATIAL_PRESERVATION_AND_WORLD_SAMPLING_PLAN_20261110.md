# JointDual 低成本改进第一、二步：保留空间先验与重构动态世界采样

日期：2026-11-10。状态：调研与设计方案，未实现，未启动训练、推理或数据生成。

本文细化前述两步：①让动态训练少破坏空间能力；②减弱动态世界与特定参考路径之间的偶然绑定。关联分析见 [ToDrawer 失败分析](JOINTDUAL_TODRAWER_FAILURE_ANALYSIS_20261030.md)。本轮不以新增海量随机静态环境或更大网络为前提；静态几何仍进入碰撞引导与验证，暂不新增静态 context 网络。


> 后续复核：路线 B 的具体实现以 [实现复核文档](JOINTDUAL_ROUTE_B_IMPLEMENTATION_REVIEW_20261110.md) 为准。特别是 joint EMPTY 样本不应强制关闭空间残差；冻结骨干阶段的纯静态样本也不产生有效训练梯度。

## 1. 目标、判断与研究依据

用户给出的最佳 JD 结果是 Warehouse 57/60、ToDrawer 12/60。这说明迁移问题值得优先研究，但不足以证明“动态训练破坏了空间能力”，更不足以证明障碍生成中的相关性是唯一原因。两步方案的目标是分别检验这两个假设，最后再组合，而不是同时修改所有模块后只看成功率。

**推荐路线：先复用静态路径与已有时空标签，建立空间保留对照；再增加一小批按任务配对的动态世界。结构上保留独立空间基础分支，新增动态残差和 timing 分支，采用分阶段冻结，最后按验证结果决定是否解冻。**

| 调研依据 | 文献实际支持什么 | 本方案如何借鉴、不能如何外推 |
|---|---|---|
| [MPD，2024/2025](https://arxiv.org/abs/2412.19948) | B-spline 轨迹先验与代价引导结合 | 保留空间先验与在线修正的分工；原模型成功率不是网络单独生成能力 |
| [ControlNet，2023](https://arxiv.org/abs/2302.05543) | 冻结预训练扩散骨干，通过零初始化连接学习新增条件 | 借鉴“起始行为不被新分支扰动”；图像控制的结果不证明机械臂规划一定获益 |
| [Learning without Forgetting，2016/2017](https://arxiv.org/abs/1606.09282) | 用旧任务输出约束减少适配中的遗忘 | 本项目还拥有旧数据，可采用 replay + 蒸馏；这是借鉴，不是原算法原样移植 |
| [Shortcut Learning，2020](https://arxiv.org/abs/2004.07780) | 训练中有用的规则可能无法迁移 | 用配对世界和分布切换检验依赖；不能仅凭相关性把 JD 判定为已发生捷径学习 |
| [Diffusion Forcing，2024](https://arxiv.org/abs/2407.01392) | 训练覆盖不同 token 噪声水平，支持更灵活采样 | 当前先保持 P/z 同一 k；异步训练/采样属于后续新契约，不能免费获得 |
| [CAMPD，2025/2026](https://arxiv.org/abs/2510.14615) | 用环境上下文和 attention 改善跨环境规划 | 多环境条件化是后续方向；前两步不能替代静态几何信息或保证任意布局泛化 |

以下比例、学习率与训练窗口均为**首轮工程提案**，不是文献结论或已验证最优值。

## 2. 当前代码给方案施加的约束

本次重新阅读的关键代码：

- [JointDual 模型](../mpd/models/diffusion_models/jointdual.py)：P 为 16×7、z 为 6、task 为 19；P/z 共用扩散 k。hz 参与空间 encoder，fusion 同时影响两种输出。当前已有 `timing_output_dropout`，仅作用于时间输出路径，不能隔离整个联合模型。
- [训练器](../mpd/joint_training/trainer.py)：支持 P/Z loss 权重、EMA、JD checkpoint warm-start/resume。没有本文定义的静态缺标签分支和分阶段参数组控制。
- [数据集](../mpd/datasets/warehouse_joint_dataset.py)：`read_label` 要求 accepted、tau_r_valid 和两种表示的质量记录。当前接口不能把纯静态路径直接当作完整联合标签读取。
- [WORLD encoder](../mpd/models/diffusion_models/world_encoder.py)：动态 world tokens；KNOWN/EMPTY/NULL 区分已知有障碍、已知为空和条件缺失。没有静态布局 tokens。
- [benchmark 世界采样](../scripts/benchmarks/oracle_sampling.py)：参考路径的 phase 同时决定锚点与交会时间。它是测试场景生成入口，本文新训练生成器应单独实现，不能修改已冻结 benchmark 世界以配合模型。
- [时空生成与拟合](../scripts/spacetime_data/warehouse_world.py)、[轨迹拟合验证](../scripts/spacetime_data/warehouse_trajectory_fit.py)：可复用运动类型、几何检查和拟合后的验证。

**“冻结时间头”不能保护空间先验；“冻结空间输出头”也不能冻结空间预测。** 输入该头的 encoder/fusion/task/world 特征仍然可能变化。需要按完整计算路径划分模块。

## 3. 第一步的数据设计：静态路径不等于 EMPTY 联合样本

### 3.1 三类数据及其监督

| 数据池 | 已知标签 | 用途 | 不允许的捷径 |
|---|---|---|---|
| S：静态空间路径 | task、P、静态场景、空间有效性 | 空间预训练、replay、保留损失 | 补零 z 或随意 10 s 后当作有效 timing 标签 |
| E：已知 EMPTY 的完整轨迹 | task、P、z、完整运动学有效性 | 学无动态障碍下的 timing，作为基线世界 | 把“未记录 world”的样本当 EMPTY |
| D：已知动态世界的完整轨迹 | task、P、z、forecast、完整验证 | 联合时空学习 | 换 forecast 却保留未重新验证的 P/z 标签 |

S 可来自已有静态 MPD 数据和其他已有场景路径；不能假定旧路径天然符合 JD codec。统一 P21、degree=5、自由变量布局、EE frame、关节限位和两端 rest-to-rest 后，重新检查拟合误差与空间碰撞。原轨迹已经是匹配格式时可直接审计复用。训练任务条件只包含运行时可获得信息，不把 teacher 的 q_goal 私下输入 pose-goal 模型。

静态路径经过合法 retiming 并验证，才能从 S 升级为 E。路径长度、曲率与速度/加速度限制不允许时，10 s 常速并不自动有效。S 中没有 z 的样本，必须在 forward 前分流，而不是让 NaN 进入网络后把 loss 乘零。

### 3.2 建议的新数据契约

```yaml
sample_kind: spatial_only | joint_empty | joint_dynamic
scene_id: metadata_only
static_geometry_hash: ...
family_id: ...                 # 同任务的路径/world/解变体共同归组
path_id: ...
parent_world_id: ...
solution_id: ...
request: {q_start: ..., ee_goal_pose: ...}
p_free: ...                    # [16, 7]
z: null                        # 缺失时不创建伪标签
valid_p: true
valid_z: false
world_availability: unrecorded  # known_empty / known_dynamic / unrecorded
world_source: null              # anchored / independent / paired
supervision_quality: ...
label_solver: ...               # reuse / retime / local_joint / full_planner
```

`scene_id/world_source/label_solver` 默认只用于采样和审计，不作为模型输入，避免新增身份捷径。训练时的 condition dropout 是另一独立操作；不能混淆“真实未知”和“已知 world 被人为隐藏”。

保留全精度 forecast 供验证；模型输入仍可复用 32 时刻/14 s 特征。复杂快速运动在 32 点下可能被压缩掉，应记录编码插值误差，不能因为网络只看 32 点就把碰撞验证也降到 32 点。

### 3.3 采样与划分

先按 task family 划分 train/validation/test，再生成其 world 与 solution 变体。同一任务的正反路径、近重复路径如有共同来源，应使用全局 parent family 防止跨集合泄漏。所有 normalization 只从训练部分计算，并固定到 checkpoint。

用于联合阶段的首轮有效监督比例可试 **S:E:D = 30:20:50**。比例是抽样概率，不要求复制文件凑数量。类内先抽 scene（如果有多个场景），再抽 family、world、solution，避免拥有大量变体的 family 占据训练。单独记录实际有效样本数和接受后的分布。

在骨干完全冻结、S 分支没有可训练模块的阶段，S loss 不产生更新，因此只需定期监控；不要浪费 30% 的优化 batch 做零梯度训练。该阶段可在 E/D 中按 2:5 归一化取样。S replay 在训练空间骨干、空间学生或部分解冻时才真正发挥作用。

## 4. 第一步的模型结构：低改动对照与推荐结构

### 4.1 路线 A：保留当前 JD 的低改动对照

增加 spatial-only forward、label masks 和 S replay；S 样本不进入 noisy-z 路径，而使用新定义的“无 timing 条件”分支/embedding，仅监督 P。D/E 仍走原联合路径。这个模式需要显式训练，不能仅把 z=0 解释成 timing 缺失。

优点是保留大部分现有参数，适合检查 replay 是否有收益。局限是原空间计算依赖 hz/fusion，添加缺条件分支后仍有共享更新，不能声称保留了原空间函数；也不能等同于恢复原 MPD 的先验。其初始化可来自现有 JD EMA，并用固定 teacher 在 S 上做输出保留。

**建议将 A 作为便宜的对照，而把完整函数隔离放在路线 B。** 不必同时启动两条长训练。

### 4.2 路线 B：独立空间骨干 + 动态残差 + timing 分支

定义：

\[
\hat\epsilon_P=B_\theta(P_k,k,a)+r\,A_\phi(P_k,z_k,k,a,W,\operatorname{sg}(h_B)),
\]
\[
\hat\epsilon_z=T_\psi(z_k,P_k,k,a,W,\operatorname{sg}(h_B)).
\]

B 是不依赖动态 world 或 z 的空间基础网络；A 输出动态条件造成的空间噪声修正，末层零初始化；T 预测时间噪声；a 是任务条件，W 是动态 world，sg 表示阻断该支路回传到 B 的梯度。world encoder E 可被 A/T 共享，但必须与 B 分离。

r 是明确的路由开关：spatial-only 时为 0；具有完整 P/z 标签的联合样本，包括 EMPTY、KNOWN 和动态条件 dropout 的 NULL，均为 1。EMPTY 下空间与 timing 也有统计耦合，不能强制其联合残差为零。不要让 r 成为“根据未来验证成功与否”选择的隐含 oracle。

```mermaid
flowchart LR
    P["noisy P_k / 扩散步 k / task a"] --> B["空间骨干 B<br/>不接 z 或动态 world"]
    B --> BASE["基础空间噪声预测"]
    B --> H["空间特征 h_B"]
    H --> SG["stop-gradient"]
    W["已知动态 world 或 NULL"] --> E["动态 World Encoder E"]
    Z["noisy z_k / k / task a"] --> T["Timing 分支 T"]
    P --> T
    SG --> T
    E --> T
    SG --> A["动态空间 Adapter A"]
    P --> A
    Z --> A
    E --> A
    A --> ZERO["零初始化输出层<br/>乘路由 r"]
    BASE --> SUM["相加得到 epsilon_P"]
    ZERO --> SUM
    T --> OUT["epsilon_z"]
    SUM --> D["同步 P/z 去噪与物理引导"]
    OUT --> D
```

最低复杂度先使用**输出残差**，而不是在每层注入 adapter。A 可用小型时序模块保留 16 个空间位置，T 保留低维 MLP/attention。若输出残差表达能力不足，再比较 decoder 特征注入；不先假定必须扩大骨干。

注意三点：

1. 零初始化只作用于残差输出投影，内部模块正常初始化；不要把内部网络、输出和乘性门都同时置零而阻断学习。
2. B 冻结且 r=0 时，空间 denoiser 与 B 完全一致；**完整规划系统并不因此与 Phase5 等价**，timing、guidance、验证仍可能不同。r=1 时，冻结 B 也不能防止 A 把最终输出改坏，需要验证与适度正则。
3. 当前 JD 不能简单删掉 hz 就成为 B。可复用原 MPD 模型及其契约，或训练/蒸馏一个独立空间学生；不是按相同 tensor shape 强行复制参数。

### 4.3 旧 MPD 的接入边界

保留旧 MPD 为 B 时，优先保留其空间 normalization、预测参数化和扩散 schedule；联合分支使用匹配的 k/alpha。若统一采用新 codec/schedule，则需要显式转换或空间学生，不能直接相加两个不同坐标/噪声水平的 epsilon。

例如两个模型分别输出 epsilon 与 x0，应先转换为同一干净物理路径或同一噪声预测坐标，再定义蒸馏。单纯执行 `strict=False` 载入不构成兼容验证。已知源模型只有空间先验时，新 T/A 从头训练；已有 JD timing 权重也不能在输入语义变化后被当成无损迁移。

## 5. 损失与分阶段冻结：推荐 A → B1 → B2 → 可选 C

### 5.1 损失定义

对有效样本分别归一化：

\[
L_P=\frac{\sum_i m^P_i\,\mathrm{MSE}(\hat\epsilon^P_i,\epsilon^P_i)}{\max(1,\sum_i m^P_i)},\quad
L_Z=\frac{\sum_i m^Z_i\,\mathrm{MSE}(\hat\epsilon^Z_i,\epsilon^Z_i)}{\max(1,\sum_i m^Z_i)}.
\]

总目标为 `λP LP + λZ LZ + λkeep Lkeep + λres Lres`，但只计算实际存在的路径。Lkeep 在静态 replay、相同噪声/条件上约束空间学生接近固定 teacher；Lres 对动态残差施加适度惩罚，用于防止无必要的大偏移，不应强到禁止绕行。spatial-only 直接 bypass A 时，没必要计算恒为零的 adapter 保留损失；joint EMPTY 不强制 bypass。

在未改变训练数据与架构前，不用现有 z010 的 λZ=0.1 作为新结构的必选值。先看未加权 P/Z、共享梯度和物理指标。λkeep/λres 也不能只按总 loss 大小定，需要看是否抑制必要的动态空间变化。

### 5.2 冻结表

| 阶段 | B：空间骨干 | E/T：world 与时间 | A：动态空间残差 | 数据与目标 |
|---|---|---|---|---|
| A：准备空间基线 | 复用则冻结；学生/适配则训练 | 不参与 | 不参与 | S，空间去噪与可选蒸馏；没有 timing 伪标签 |
| B1：先学时间 | 冻结并 eval，特征 detach | 训练 | 关闭、冻结 | E/D 的有效 P/z；输入 noisy P_k，不只给 clean teacher P |
| B2：加入动态空间修正 | 继续冻结 | 继续训练 | 开启并训练 | E/D 联合监督；同时定期检查 S 空间保留 |
| C：可选小范围联合微调 | 仅解冻末端 decoder/输出等指定参数 | 训练 | 训练 | S/E/D 混合；保留 teacher/replay；更小骨干学习率 |

B1 只让 T 学会在 noisy 空间状态与 world 下恢复 z，不应要求 B1 本身完成所有动态绕行任务。B2 才引入动态对空间的修正。两个阶段均使用和未来同步采样匹配的 noisy P_k/z_k；如果 B1 只见 clean P，后续联合推理会产生输入分布差异。

```mermaid
flowchart TD
    S["已有静态路径与空间模型"] --> AUDIT["核对 codec / normalization / schedule"]
    AUDIT --> A["阶段 A：复用空间模型或训练空间学生"]
    A --> G0{"空间基线可接受？"}
    G0 -->|否| FIX["修正表示或数据覆盖<br/>不进入联合训练"]
    FIX --> A
    G0 -->|是| B1["B1：冻结 B<br/>训练 E 和 T"]
    B1 --> B2["B2：保持 B 冻结<br/>训练 A、E、T"]
    B2 --> G1{"动态指标改善且空间保留？"}
    G1 -->|是| KEEP["保留冻结版本作为候选"]
    G1 -->|不足| DIAG["先分辨缺数据、引导不足或容量受限"]
    DIAG --> C["必要时 C：少量解冻 B<br/>加入 replay 与保留损失"]
    C --> CHECK["同预算验证并与冻结版本比较"]
```

**不建议一开始就预定必须全量解冻。** 若冻结 B 的版本已满足需求，可停在 B2。若空间基础分布对某任务根本没有支持，adapter 与 replay 也不能保证补足，可能仍要增加对应空间数据。

### 5.3 实施细节与首轮预算

- B1/B2 将 B 参数 `requires_grad=False`、从优化器组移除、固定其 dropout/运行统计；本方案显式 detach 特征。仅“学习率设 0”不是完整冻结规范。
- A/E/T 参数组明确记录；E 被共享时，更新它会同时改变空间残差和 timing，不能把 T head 冻结称为“时间函数不变”。
- C 新解冻参数使用独立参数组，明确重置或恢复 optimizer 状态；新模块 EMA 以实际参数初始化，冻结参数 EMA 保持一致。每次阶段转换保存新配置与 provenance。
- B1/B2 可先给新模块 lr=1e-4、有效 batch≈256；C 可从 adapter/time 3e-5、B 3e-6 的数量级试起。它们是起始提案，不是推荐长训的理由。
- 首轮每阶段采用 5k–10k 更新的短窗口观察趋势，能否收敛取决于数据与初始化；不把固定步数当成功门槛。B2 无改善先诊断，不无限延长。
- 当前 P/z 共用一个 k，保持同步采样。想提前结束 timing 或空间多去噪几轮，需要匹配的训练设计；不属于本轮低成本改动。

## 6. 第二步：降低参考路径与动态世界的偶然绑定

### 6.1 保留物理关联，削弱生成器身份信息

当前典型生成链为：静态环境 S、任务 a → 参考路径 R → 动态世界 W → 成功解筛选后的 P/z。W 因而可能泄露 R 的空间走向。解决目标不是让最终解与 S/W 独立——那会违背规划问题——而是让同一任务有多种 W，同一类 W 能对应多种合法空间处理方式。

训练数据不能继续只增加“同一个参考路径上换几条相似障碍”。应同时增加工作空间独立世界、配对反事实时序和多个参考路径来源，并记录接受后的偏移。

### 6.2 三种非空世界来源

| 来源 | 生成方式 | 首轮非空世界提议比例 | 代价与风险 |
|---|---|---:|---|
| anchored | 沿参考路径选交会锚点，但随机选择路径/部位/时刻 | 40% | 容易制造有效冲突，仍保留路径依赖 |
| independent | 在固定 robot-base 工作空间区域采样初态、方向、速度/模式，不读取本任务参考路径 | 30% | 便宜，但可能大部分不干扰 |
| paired | 从一个 world 改变到达时间、方向或速度，生成同任务 world 组 | 30% | 可复用求解结果，但每个变体必须重新验证 |

比例为 proposal 层，不代表接受样本自动保持该比例。生成尝试数、通过数、拒绝原因、最终训练权重必须分别记录。EMPTY 由 E 数据池单独安排，不与上述 40/30/30 相加。

**anchored 改动：** 不让同一任务始终绑定唯一 RRT 路径；已有多个有效静态路径时轮流选用，不需要每次重新求解。不能把参考路径 ID、phase anchor 或最终 teacher 路径额外输入模型。对同时/先后到达分别采样并打乱物体顺序，不让物体序号编码到达次序。

**independent 改动：** 初态/速度从固定区域库按机器人可达范围采样；区域库不根据当前参考路径移动，也不因 Warehouse/ToDrawer 名称更换速度分布。障碍允许穿静态环境和彼此穿模，保持与既定任务设定一致；连续运动全程保护机械臂底座，初始机械臂碰撞等不可接受任务按统一规则拒绝。

**paired 改动：** 保持 task、shape/size、基本运动类型不变，改变到达时间；或保持时间表、改变运动方向。时间平移后重新生成完整 [0,14] forecast，不能越界后 clamp 成不真实的静止段。先后差异按实际轨迹碰撞检查确定，不仅由生成器的“early/late”名字判定。

### 6.3 同任务 world 组的建议形式

从少量独立 family 建立首轮诊断集合，每个 family 目标收集以下不同作用的世界，缺少某类时显式留缺，不伪造：

1. EMPTY 或已验证不干扰的世界。
2. 对同一路径，只改变 timing 就能解决的世界。
3. 有效交会且需明显空间修正的世界。
4. 同运动模板的早/晚到达配对，验证解是否随之改变。

第 3 类只能记作“在给定固定路径 timing 求解预算下未解决、联合求解成功”，不能据此数学证明必须换路或不存在 timing 解。

一个低成本 pilot 可先选 **1k–2k 个 train family，每个约 3–4 个 world**，作为量级提案而非性能保证；从已有解复用和时序变体开始。validation 另选独立 family，paired 变体不跨 split。先比较原采样与混合采样的接受率/信息量，再决定是否扩充。

### 6.4 防止“去相关”变成只训练容易样本

独立随机障碍很可能不干扰参考轨迹。不能全部丢掉，否则通过“只保留会撞到参考轨迹的世界”又重新引入强路径条件；也不能全保留，否则动态难度下降。

建议在提议后标记 `reference_clear / reference_conflict`，二者都保留，按桶采样，报告各桶接受率。进一步区分 `reuse / retime / local_joint / full_planner` 来源。数据行必须保存 proposal 概率或可复现的采样规则，使重新加权可追溯。该方案只降低绑定强度，不声称实现严格统计独立。

同一个 world 可以尝试用于不同任务，但要重新验证或求解，且仍按原 task family 划分。不要通过复制同一 world 到 train/test 制造隐藏关联。模型不能拿到“这是 independent 世界”这样的生成器标签。

## 7. 低成本标签生成流程

```mermaid
flowchart TD
    TASK["按 split 选 task family<br/>读取已有静态路径和时空解"] --> MIX["提议世界<br/>anchored / independent / paired / EMPTY"]
    MIX --> GUARD{"全程底座保护与任务初态有效？"}
    GUARD -->|否| REJECT["记录拒绝原因与 proposal 来源"]
    GUARD -->|是| V["验证已有 P/z 在新 world 下的轨迹"]
    V --> OK1{"全部约束通过？"}
    OK1 -->|是| SAVE["保存完整有效标签与 provenance"]
    OK1 -->|否| RT["固定路径重新优化 timing"]
    RT --> OK2{"通过统一验证？"}
    OK2 -->|是| SAVE
    OK2 -->|否| LOCAL["局部空间与时间联合修正"]
    LOCAL --> OK3{"通过统一验证？"}
    OK3 -->|是| SAVE
    OK3 -->|否| BUDGET{"仍有完整求解预算？"}
    BUDGET -->|是| FULL["完整时空 planner<br/>多解拟合并验证"]
    FULL --> OK4{"至少一个合格解？"}
    OK4 -->|是| SAVE
    OK4 -->|否| FAIL["保存失败记录，不作正标签"]
    BUDGET -->|否| FAIL
    SAVE --> SAMPLE["family / world / solution 分层抽样"]
```

统一验证包括静态、自碰撞、动态碰撞、关节位置/速度/加速度、EE goal、两端边界、duration/forecast coverage；改变 timing 后也必须重查动态碰撞。若同时训练 c/tau_r，要分别验证实际解码轨迹，不能因为 c 合格就推断 tau_r 合格。

保留足量空间改变样本和非最短时长的有效解，避免最便宜的 retime 样本占满数据。某一求解器失败不代表任务无解，记录 `solver_budget_exhausted` 等具体原因。不能反复重采样直到每个任务都成功，然后只报告接受样本。

预算可以按各层调用次数和累计 CPU/GPU 时间控制；“1k family”不是固定成本，因为狭窄场景的最后一层可能主导耗时。pilot 应先测成本再决定扩充。当前 benchmark 仍保持冻结，不使用测试结果决定生成哪些训练 world。

## 8. 两步如何分开验证、再组合

| 版本 | 空间保护 | world 生成 | 作用 |
|---|---|---|---|
| V0 | 当前 JD | 当前数据 | 保留原始基线 |
| V1 | 路线 A 或 B，先只选一种 | 当前数据 | 检验空间保护本身 |
| V2 | 与 V0 相同模型/配方 | 混合与配对 worlds | 检验数据生成本身 |
| V3 | 与 V1 相同 | 与 V2 相同 | 检验是否互补 |

先做短窗口，再对有收益的方向延长。数据实验控制训练 family、有效样本预算和训练更新数，尽量只变 world 生成；模型实验记录新增参数量、teacher 成本与总训练计算。不同版本不应各自任意调到测试集最佳后直接比较。

评估至少区分：

- **空间保留：** EMPTY 场景候选无碰撞率、goal 合格率、存在完全合格候选的任务比例；同时比较相同物理引导预算下的系统结果。
- **动态作用：** 固定任务改变 W 后的碰撞/合格率，以及 timing/空间响应；不能仅以“输出变化更大”当成有效响应。
- **捷径诊断：** anchored、independent、paired 三类测试分桶；在未见生成分布上是否维持能力。WORLD-shuffle 只用于消融诊断，不把换乱 world 后旧标签当训练正例。
- **迁移：** Warehouse/ToDrawer 分开统计。如果加入 ToDrawer 训练路径，必须标记为适配实验，另留未参与训练和调参的任务；若要声称未见布局泛化，则留出整个布局。
- **代价：** 无效时长、静态/动态/自碰撞、goal/运动学失败分别统计；报告完整规划耗时，不能只报告网络前向。

成功标准应是空间保留与动态规划指标的 Pareto 改善，而不是总 loss 降低。可以预先定义可接受的空间退化幅度，但不应用同一批 60 个测试任务反复选择该幅度。多采样 seed 不能代替多训练 seed。

## 9. 实施清单与范围边界

| 改动位置 | 第一步需要的改动 | 第二步需要的改动 |
|---|---|---|
| dataset/snapshot | 接收 S/E/D；valid_z；独立 spatial-only loader；split/provenance | world_source、parent_world、solution、proposal/接受率记录 |
| model | 路线 A 的缺 timing 分支，或路线 B 的独立 B/A/T/E | 首轮保持同一动态 feature 契约，不加入来源标签 |
| loss/trainer | 分流 forward、masked loss、阶段参数组、EMA、保留损失 | 分层采样和分桶验证，记录配对世界 |
| 数据生成器 | 静态路径到统一空间 codec 的审计/转换 | 新增独立/配对 proposal，分层产标签，不改冻结测试世界 |
| sampler/runtime | 新结构显式新版本；空间/时间坐标与 schedule 一致 | 使用完整 oracle world；静态几何继续供 guide/validator |

已有 `timing_output_dropout`、λZ 调整可以作为各自独立正则化对照，但不替代以上隔离与数据设计。新的 frozen-backbone 结构也不是原 JD checkpoint 直接 resume；需要明确的迁移报告和版本标识。

**最低成本落地顺序：** 先做 S/E/D 数据契约与路线 A 的短对照；若已有独立空间模型可直接复用且希望明确保留其函数，则优先转路线 B，停留在冻结 B 的 B1/B2。第二步先生成少量配对与 independent worlds，通过验证/retime 复用标签；确认收益后再补完整 planner 求解的空间绕行样本。不要在首轮同时引入多静态布局、大骨干、异步去噪和新 timing 表示。

前两步旨在减少旧能力丢失和采样偏差，不能让缺少静态几何输入的网络自动识别任意新布局。若两步后 EMPTY ToDrawer 仍明显不足，应把预算转向空间任务覆盖或少量静态 context 数据，而不是继续增加同一 Warehouse 的动态 world 数量。
