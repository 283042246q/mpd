# JointDual 在 ToDrawer 的失败分析：数据、网络、训练与推理

日期：2026-10-30。范围：Panda、给定障碍物运动的单次规划。本文只静态阅读仓库代码、配置和已有训练诊断，并检索论文；没有运行训练、模型评估或推理程序。下面的实验均为后续建议，不是本次已完成结果。

## 1. 判断与优先级

**当前证据最支持“跨静态场景的先验/任务分布不足，加上与 Phase5 显著不同的推理修正能力”，而不是已经证明 JointDual 架构本身失败。** 时间过拟合在部分旧模型上有明确证据，但不能直接归因到当前 multiworld c 的 z010。下一步首先应该定位生成候选和引导分别损失了什么，再补空间任务与静态场景覆盖；不建议立即扩大整个网络，或继续单纯压低时间损失权重。

| 因素 | 已有证据 | 判断强度 | 建议顺序 |
|---|---|---|---|
| 推理流程与 Phase5 不同 | sampler、guidance、时间初始化、优化器、验证均有代码差异 | 差异确定；对性能的贡献尚未量化 | 第一优先，先做公平诊断 |
| 数据/条件分布偏移 | JD 训练为 Warehouse；ToDrawer 布局及目标区域不同；WORLD 无静态几何输入 | 确定存在迁移；是否主因待配对消融 | 与推理诊断并行准备 |
| 空间先验覆盖和任务难度 | multiworld 增加 world 变体，不等于增加独立空间任务；数据经过成功筛选 | 中高可信风险 | 优先于扩大骨干 |
| 时间过拟合及共享梯度失衡 | main 旧模型有明确诊断；multiworld 明显缓解 | main 已证实；不能外推 z010 | 分模型处理 |
| 网络容量/耦合方式 | 动态条件在空间瓶颈注入，时间特征参与整个空间编码；有结构性限制 | 合理假设，不是已验证主因 | 控制变量后再改 |
| 坐标、归一化或 codec 实现错误 | 阅读未发现 train/runtime task 排列明显不一致 | 未证实，也未由静态阅读彻底排除 | 在实验前核查契约 |

这里有两个不同目标：一是让当前 ToDrawer 系统更可靠；二是证明联合生成相对分离模型的优势。前者允许场景微调和优化器增强；后者还需要同数据、同骨干预算和同优化器的对照，不能仅比较当前两个完整系统。

## 2. 用户提供的统计说明了什么

以下直接采用用户给出的 60 个任务统计，完全合格按用户指定的 goal 距离 **3 cm / 5°** 解读。原表脚注及产生该表的逐候选文件路径未提供，本次没有重算这张表；若“完全合格”还包含速度、加速度、边界条件等，应在最终统计中继续保留这些条件。

| 任务级统计 | Phase5 | z010 |
|---|---:|---:|
| 存在无碰撞候选 | 43 | 17 |
| 存在完全合格候选 | 37 | 1 |
| 存在无碰撞但不合格候选 | 42 | 17 |
| 无碰撞候选全部不合格 | 6 | 16 |
| 所有可评估候选都碰撞 | 17 | 42 |
| 无法完整评估 | 0 | 1 |

可直接推导：

- 无碰撞候选的任务覆盖率：Phase5 **71.7%**，z010 **28.3%**。
- 完全合格候选的任务覆盖率：Phase5 **61.7%**，z010 **1.7%**。
- 在存在无碰撞候选的任务中，至少一个候选完全合格：Phase5 **37/43=86.0%**，z010 **1/17=5.9%**。
- 这些是任务级“存在性”统计，不是逐候选成功率，也不是系统最终选中轨迹的成功率。第三行与第二行可以重叠，不能相加；z010 的 1 个合格任务也可以同时存在不合格候选。

**至少存在两层问题：候选缺乏无碰撞覆盖，以及无碰撞候选难以完成目标/其余约束。** 只改最终 score 不会给原本没有合格候选的任务创造解。在保留当前候选池的前提下，即使选择器知道真值，z010 的任务成功上限也只有 1/60。只增强碰撞项也不够：16 个任务已有无碰撞候选，却全部不合格。

不过，42 个“所有可评估候选都碰撞”的任务尚不能区分静态碰撞、动态碰撞、自碰撞；16 个无碰撞但失败任务也不能自动解释成仅位置误差。需要进一步拆分。那个无法完整评估的任务应单列，不能默认算成碰撞。

**阈值不可混用。** 当前 [JD runtime 配置](../scripts/inference/cfgs/config_EnvWarehouse-RobotPanda-jointdual.yaml) 默认 1.5 cm / 1.5°；[oracle benchmark](../scripts/benchmarks/cfgs/oracle_single_plan.yaml) 也使用更严格阈值。它们与本表的 3 cm / 5° 不是同一实验口径。JD 内部先按严格阈值拒绝，再由外部放宽阈值，可能无法恢复被丢弃候选；全候选分析必须从筛选前数据开始。不能用之前的小样本 report 替代本表。

## 3. JD 与 Phase5 是否只差一个模型？

**不是。Phase5 joint 是空间扩散先验加推理时联合优化；JointDual 是空间和时间共同加噪、共同去噪，再叠加自己的联合引导。** Phase5 joint 本身不调用 F1/F2/F3 使用的独立 timing diffusion。

主要依据：[Phase5 engine](../scripts/runtime/space_time_runtime_engine.py)、[Phase5 guide](../mpd/inference/space_time_guidance.py)、[旧 DDIM](../mpd/models/diffusion_models/diffusion_model_base.py)、[JD sampler](../mpd/inference/jointdual_sampler.py)、[JD guide](../mpd/inference/jointdual_guidance.py)、[JD engine](../scripts/runtime/jointdual_runtime_engine.py)。

| 环节 | Phase5 joint | JointDual 当前实现 |
|---|---|---|
| 空间先验 | 原 MPD 空间模型与其数据/归一化 | JD 自己训练的联合 denoiser，不能默认继承原 MPD 能力 |
| 时间初始化 | 从 nominal 10 s 的线性 timing spline 初始化 | 六维标准化 z 从高斯噪声开始，与 P 同步 DDIM |
| 网络输入 | 空间 noisy state、任务条件 | P_k、z_k、同一个扩散步 k、task19；WORLD 再输入动态 tokens |
| 时间更新 | timing control points 使用带偏置修正的一阶/二阶矩 Adam 式更新，默认 lr=0.08 | 标准化 z 的去噪及 clipped gradient descent，默认 lr=0.02 |
| 空间引导位置 | 旧 sampler 支持 noisy-space 和 clean-x0 两条分支；ToDrawer YAML 默认 `compute_costs_with_xrecon=false` | 在预测 clean P0/z0 上修正，然后 DDIM 更新 |
| 空间步长/裁剪 | 旧 sampler 的 guide_lr、prior mixing、max_perturb、value/norm clipping 等 | 固定 space_lr=0.01，整条候选 P 梯度范数上限 2，再 clamp P 到 [-1,1] |
| EE 目标引导 | 旧配置支持 position/orientation 权重从 1 到 3 的后段调度 | 当前 guide 的 SE(3) log 位姿平方项固定权重 1，无对应 ramp |
| 静态与自碰撞 | 原 spatial guide 路径，包含其 reduction、剪枝与配置 | guide 中单独实现静态 hinge、自碰撞 surrogate，固定 10 和 1 权重 |
| 动态与运动学代价 | `SpaceTimeCostEvaluator` | 复用该 evaluator，但不是复用整个 Phase5 guide |
| 超出 duration | 从已有时间状态回溯到可行区间 | 由采样 z 解码，显式 deadline penalty；仅对时长可行候选计算动态风险 |
| 输出有效性 | 原 dense validator、runtime 输出检查及排序 | 单候选 canonical phase + ≤10ms 时间检查，内部还有 goal/boundary 筛选 |
| 选择 | 原空间评分再组合时空分数 | 复用部分 ranking helper；进入排序的候选集合及配置不必相同 |

### 3.1 不能把相同迭代次数当作相同优化强度

仓库 benchmark 可以统一 64 candidates、32 steps、guide fraction 0.3、5 次末端 refine。但它不会自动统一：噪声步网格、目标权重 ramp、先验混合、梯度坐标、裁剪尺度、优化器、累计位移和内部筛选标准。原 ToDrawer runtime YAML 的 15 steps / 6 guide steps / eta=0.5 也不能直接当作统一 benchmark 的实际设置；必须读该轮保存的 runtime YAML 和 execution contract。

JD 默认一次 refine 的 P 更新满足归一化坐标下 `||ΔP||₂≤0.01×2=0.02`，回溯和 clamp 还可能减小它。32×0.3 向上取整得到 10 个 guided steps，加 5 个 final steps，共 15 次直接修正，单次修正范数之和上界为 0.3。这只是**各次 guide 更新的预算**，不是最终轨迹偏移上界，因为中间有去噪映射。它足以说明不能只按“都做 15 次引导”认为作用相等。

此外，JD 将静态、目标、时空项合并后再裁剪；当碰撞梯度很强时，goal 方向的有效更新可能变小。此处是代码机制推断，需要分项梯度/goal 随步骤变化才能判断是否实际发生。

### 3.2 两个容易影响 OOD 的机制

**时间不可行会中断动态修正。** JD guide 只有 duration 在 [2,14] 内才计算该候选的动态风险；不可行候选仍受静态、目标、运动学和 deadline 修正，但暂时没有动态碰撞梯度。对于 c，时间依赖 softplus 密度积分；对于 tau_r，Tmin 随空间路径变化，若 Tmin>14，tau 不能单独把时间压回 14。z010 是 **c 模型**，不能用 tau_r 的 Tmin 问题直接解释它。检查应统计不可行候选占比及持续步骤，不能直接把风险门控改成 forecast 越界外推。

**目标是软约束。** JD 固定起点和两端静止，但最后一个自由空间控制点决定终点关节位置；给定 Cartesian pose 没有唯一 q_goal 可直接硬填。加入 IK 多解或末段投影可作为后续方案，但必须只用请求里的目标，不能读 teacher/RRT 的 q_goal；修改后重查全轨迹的静态/动态碰撞、运动学和边界。

### 3.3 复用 Phase5 的思想是否有问题？

复用物理定义、FK、SDF、动态世界和外部验证很合理。风险是把适配旧空间先验的超参数当成新联合先验的有效参数，或者以为使用同一 evaluator 就已实现同一算法。反过来，也不能直接把旧 noisy-space guide 原样贴到 JD 上：JD 的 z 是标准化潜变量，c/tau_r 的解码 Jacobian 不同，空间和时间还会互相改变后续网络输出。

建议保留一个共同物理目标和评价器，让不同 sampler 显式选择坐标、优化器与 schedule；比较“原生完整系统”与“共同优化器下的先验质量”两组实验。前者回答工程表现，后者才能帮助归因。

## 4. 数据：优先增加什么，而不是仅增加多少

### 4.1 当前 WORLD 没有编码抽屉静态布局

[dataset](../mpd/datasets/warehouse_joint_dataset.py) 的 WORLD_CONTRACT 是 32 个时刻、14 s horizon、13 维动态 features；[world encoder](../mpd/models/diffusion_models/world_encoder.py) 编码动态物体形状/尺寸/位置/运动与时间，并区分 KNOWN/EMPTY/NULL。没有静态 primitive、抽屉板面或静态 SDF tokens。

因此，虽然 JD 的**碰撞引导和验证**可以看到 ToDrawer，denoiser 自身看不到抽屉几何。更换 runtime scene 不等于完成了静态条件化。Warehouse 到 ToDrawer 同时改变目标区域、姿态、可通行空间和绕行拓扑；这比同一 Warehouse 中换几条动态轨迹更大的迁移。

[ToDrawer 区域配置](../scripts/inference/cfgs/start_goal_regions/EnvOpenDrawerShelf-RobotPanda-regions-to-drawer.yaml) 的目标约在 x∈[-0.26,-0.18]、y∈[0.50,0.54]、z∈[0.28,0.32]，有特定侧向进入姿态。JD 的 EE 条件使用 Warehouse 训练统计对位置和旋转矩阵元素标准化。当前 loader 与 runtime 的字段顺序一致：q_start、平移 xyz、行优先旋转矩阵；但训练中变化很小的旋转元素可能使 OOD 标准化值变大。**这是需审计的风险，不是本次已经测到的归一化故障。** 不应靠推理端任意 clip task 掩盖；那会把不同目标混为相同条件。

### 4.2 multiworld 不等于空间任务多样性翻倍

已有 [八模型分析](../scripts/train/jointdual_eight_20261022/review.md) 记录：

| 数据 | 训练样本 | 独立 train family | 平均每 family 样本 |
|---|---:|---:|---:|
| main | 157,028 | 109,574 | 1.433 |
| multiworld | 324,982 | 80,191 | 4.053 |

multiworld 增加了同 family 的 world 变体，并加入 EMPTY；其独立 family 反而更少。其 catalog 来自历史上在较多障碍下求解成功的任务，且通过 refit/有效性筛选。这会改变空间难度和可表示性分布。增加同一批 family 的障碍样本有价值，但不能补齐新的进入姿态、狭窄抽屉轨迹或未见静态拓扑。

旧 [teacher 审计](jointdual_review_20261017.md) 还记录：主要 teacher 是 torch-forest 时空 RRT-Connect 类方法，不应统称 STRRT*；保留多个 raw 解不代表多个解都进入监督，原流程按顺序找到首个拟合成功解便返回。该历史审计不自动代表所有新数据，扩充前应对实际 snapshot 再核实。

### 4.3 建议的数据扩充顺序

1. **优先补空间 task family。** 扩大起点构型、目标姿态、进入方向、狭窄通道与绕行拓扑，记录关节空间和 EE 空间的覆盖。保留 EMPTY 静态任务，验证空间能力是否独立成立。
2. **补静态布局。** 如果要固定两场景实用化，可做 Warehouse + ToDrawer 混合训练；若要宣称未见布局泛化，必须加入多布局训练并保留整布局测试集，同时提供静态几何条件或明确由在线优化负责布局适配。
3. **在这些 family 上配对不同 world。** 0–5 障碍、同时/先后/分组到达，包含不同时间下同路径的可行/不可行变化；不能只按 world 行数衡量覆盖。
4. **同一 task/world 保留不同有效解。** 区分空间绕行、先过/后过、减速/等待；重新验证每条拟合解。纯等待在严格单调 phase timing 中可能只能近似表达，应记录拟合拒绝率与等待保真度。
5. **记录 teacher 失败与 refit 拒绝。** 失败不是正标签，但有助于识别被成功筛选过滤掉的区域。新增数据应对空间难度分层，不仅随机补容易成功的任务。

训练层次宜为 layout → task family → world → solution，避免一个 family 的几十个变体主导训练。严格划分 family；要研究新布局时还要 layout-disjoint。当前 60 个测试任务若参与调参或数据生成，就不能继续当作未见测试集。ToDrawer 适配实验与真正零样本迁移应分别报告。

## 5. 时间过拟合、损失权重与 z010

### 5.1 已有证据必须按模型区分

[main WORLD tau_r 固定噪声诊断](../diagnostics/generalization/main-world-taur-seed20261023/analysis.md) 显示，61k→200k：train Z 下降 28.72%，validation Z 增加 40.84%，支持时间泛化退化；低到中噪声 k=0–59 贡献约 92.13% 的验证增量。它并未定位过拟合只发生在 timing head。

八模型分析中，main WORLD 200k 的共享时间/空间梯度范数比约 10；multiworld 约 4–5。multiworld WORLD c/tau_r 在 200k 的时间 loss 相比最低点仅恶化约 0.42% / 0.95%，与 main 的严重退化不同。平均共享梯度 cosine 接近零，现有证据更偏向尺度失衡，不能直接说存在持续强方向冲突。

multiworld WORLD 相对 KIN 在动态样本的空间噪声 loss 改善仅约 1%，时间改善约 6.65–8.22%。这支持“目前 world 条件收益更多体现在 timing”这一观察，但 **噪声 MSE 改善比例不是规划成功率，也不能证明空间 attention 没起作用**。

### 5.2 z010 已经进行了空间优先的损失调整

根据 [checkpoint manifest](../diagnostics/jointdual_inference_round1_20261025/checkpoints.json) 及对应目录的 `config.json / resume.json`，manifest 中 z010 是 `jdworld_c_multi_from135k_z010/step-00215000.pt`，EMA、v2、multiworld、c：

- 从原 multiworld WORLD c 的 135k checkpoint 恢复。
- learning rate 从 1e-4 改为 3e-5。
- `loss_weight_p=1`，`loss_weight_z=0.1`。
- 215k 的记录为 validation P≈0.0431094、Z≈0.2730124，未加权和≈0.3161218。

若用户本表的 z010 实际使用其他 step，应以本表运行 manifest 为准，不能仅凭目录简称确定 checkpoint。

这至少排除了“还从未尝试提高空间损失相对权重”的说法。它不能证明低权重有害或有效：这次分支**同时改变学习率、时间权重，并继续训练**，需要同起点、同学习率、同训练预算的对照。z010 比旧点的 Warehouse validation P 略好，也不代表 ToDrawer 可行率应更好。

另外，10 月 22 日 review 中“loss 权重尚未接入”的表述已过期：[当前 training_loss](../mpd/models/diffusion_models/jointdual.py) 和 [trainer](../mpd/joint_training/trainer.py) 已支持独立 P/Z 权重与 resume overrides。

### 5.3 如何理解“space 占比”

当前损失是 `L = λP mean((εP_hat−εP)²) + λZ mean((εZ_hat−εZ)²)`。P 为 16×7，z 为 6，但两个 block 分别取 mean，不能从 112:6 推断空间天然占优，也不能按坐标数量直接设权重。应区分：损失权重、共享层实际梯度、空间网络容量、空间训练数据覆盖、推理修正预算。这五件事不能互相替代。

优先以物理指标选 checkpoint；同时记录未加权 P/Z、按 k 分桶、共享梯度范数、clip 比例。保持 EMA 与固定验证噪声口径。若再做权重实验，可在同一起点、lr=3e-5 下比较 λZ=1/0.3/0.1；这是候选对照，不是建议全部长训。没有证据支持继续无限减小 λZ。时间分布退化会反过来改变空间条件以及动态避障。

## 6. 网络改造与分阶段训练

### 6.1 当前架构的实际耦合

[JointDualDenoiser](../mpd/models/diffusion_models/jointdual.py) 使用空间通道 [32,64,128,256]、timing width 128、joint width 256。16 个空间位置经三次下采样变为 2 个瓶颈位置。z_k 与扩散步、任务先生成 hz；hz 参与空间 encoder 各层条件；空间瓶颈与 hz/task/time 经 fusion 再影响 decoder 和 timing head。WORLD 的空间 cross-attention 在瓶颈处，时间支路也有自己的 world attention。

所以它不是两个互不干扰的网络。时间更早出现验证退化，不意味着“时间头参数太多”；共享 encoder/fusion 也参与时间预测，时间特征还影响空间预测。

### 6.2 改结构的优先级

**首先让空间分支获得缺失信息和强先验，其次再增加容量。**

- 增加单独 static geometry encoder，静态和动态有明确 type/mask，采用多尺度空间 attention 或较晚的空间 decoder attention，使末端进入抽屉等局部修正不只依赖两个瓶颈 token。先做单一注入位置消融；不应一开始同时增加所有层和 token。
- 空间 decoder/task encoder 与 timing head 适度解耦，world/task 的低层共享与高层专用可以并存。保留可控的双向融合或残差门控，观察 timing 是否在没有看清空间路径时影响空间去噪。
- 如果充分覆盖的数据上 train P 与 validation P 都偏高、增加空间容量能一致改善，才考虑空间 channels 扩大或更多 block。验证差距大时扩容反而可能加剧过拟合。
- 更丰富的 goal encoding，例如固定尺度平移与连续旋转表示，可以作为新契约研究；改变表示需要重新训练/迁移，不能直接改旧 checkpoint 输入。
- World CFG 的 dropout 当前仅把 world 置 NULL，不丢 task。提高 cfg_scale 增强的是 world 条件，不是通用“目标到达力度”；也不是静态几何条件的替代品。

### 6.3 是否可以先训一部分，再冻结训另一部分？

**可以，但当前图中“冻结时间头”并不等于冻结时间函数；“λZ=0”也不等于空间彻底独立。** 共享 time/task/fusion/encoder 更新仍会改变 z 输出；即使 timing 模块参数冻结，其激活依赖的上游表示仍可能变化。冻结后还需处理 AdamW 参数组/动量和 EMA，不能只修改 loss 字段。

推荐一种可解释的三阶段方案：

| 阶段 | 训练重点 | 冻结/连接策略 | 进入下一阶段的条件 |
|---|---|---|---|
| A：空间预训练 | 多场景静态/几何任务、目标到达与空间噪声预测 | 给空间准备不依赖随机 timing 的基础分支；timing→space 通道先关闭或使用显式可用性条件 | EMPTY 场景的无碰撞与 goal 合格覆盖达到合理水平 |
| B：时间与世界适配 | 在有效路径条件下学习 timing/world 响应 | 冻结空间基础分支；timing 用可控的 stop-gradient 空间特征，训练新 timing/world 模块 | 未见 family/world 的时间指标与动态可行率改善 |
| C：低学习率联合微调 | 恢复空间/时间双向协同 | 逐步打开融合，空间较小学习率，保留空间任务 replay/蒸馏约束 | 同时改善联合物理指标，不只是加权 loss |

这是需要实现的训练设计，不是现有 trainer 的现成开关。阶段 B 若只见 clean P，而推理时见 noisy P_k，将产生条件分布不匹配：要么训练匹配的 noisy 条件，要么明确采用先空间后时间的 factorized 推理，随后在阶段 C 学会联合去噪。

同理，当前 JD 两分支训练共用一个 k。不能不改训练就在推理时随意“空间去噪更多步、时间提前结束”，再把得到的分布视为原联合模型。若希望异步噪声，应在训练中显式输入 kP/kZ 并覆盖相应组合。

较低成本的版本是先保留强 Phase5/MPD 空间模型作为 teacher，通过相同条件和噪声监督 JD 空间输出，配合 timing 学习，再逐步解耦。旧模型与 JD 虽然都产生 16×7 自由变量，模块结构、条件编码和 normalization 并不因此相同；现有 warm-start loader 面向 JD checkpoint，不是任意 MPD 权重转换器。

如果当前主要目标是尽快得到可靠 benchmark，可保留强空间 prior + timing 条件模块作为实用基线，并把真正 joint 模型视为待证明的研究分支；没有必要为保留“完全联合”而放弃有效空间先验。

## 7. 近期文献如何支持改进方向

检索截至 2026-10-30；下列均链接论文或作者项目。论文支持方法选择，不构成本项目改动必然有效的证据。

| 文献 | 与当前问题直接相关的内容 | 对本项目的启示和边界 |
|---|---|---|
| [MPD，2024 预印本、2025 修订](https://arxiv.org/abs/2412.19948) | 学习 B-spline 轨迹先验，结合代价引导形成规划过程 | 完整系统的结果取决于先验和引导两部分；训练 MSE 不能替代规划指标 |
| [DiffusionSeeder，2024](https://arxiv.org/abs/2410.16727) | 学习多模态种子，再由运动优化细化；涉及拥挤柜体等场景 | 对 ToDrawer，强种子加可靠 refinement 是直接相关路线；不是证明简单增加采样数就够 |
| [CAMPD，ICRA 2026](https://meco-group.github.io/campd/)；[论文](https://arxiv.org/abs/2510.14615) | 用 attention 将可变数量、与传感器无关的环境上下文注入 U-Net | 支持静态几何条件化路线；只有动态 tokens 不能等同于其环境泛化设置 |
| [SceneDiffuser，CVPR 2023](https://arxiv.org/abs/2301.06015) | 结合场景条件生成、优化和目标规划 | 信息输入与后续优化都重要；不是机械臂时空联合分支的直接验证 |
| [JM2D，CoRL 2025](https://arxiv.org/abs/2509.08775) | 指出生成模块与优化模块直接拼接可能不兼容，提出联合采样框架 | 支持检查 denoiser 与 guide 的相容性；其 joint 指模块组合，不是本仓库 P/z joint |
| [SMD，ICML 2025](https://arxiv.org/abs/2502.03607) | 把约束优化嵌入多机器人 diffusion sampling | 可借鉴可行性修正；不能把该问题的约束保证直接转移到 Panda 非凸 FK/碰撞约束 |
| [MD-COAS，2026-07 预印本](https://arxiv.org/abs/2607.14455) | model-based diffusion 中结合软约束、硬投影和自适应调度 | 提示 guidance schedule 和约束恢复本身值得研究；它不依赖示范学习，不能用来支持 JD 数据量结论 |
| [GradNorm，ICML 2018](https://proceedings.mlr.press/v80/chen18a.html) | 根据梯度尺度和训练速度动态平衡多任务 | 若固定权重确实有效但难选，再考虑自适应；不要求梯度比恒等于 1 |
| [PCGrad，NeurIPS 2020](https://arxiv.org/abs/2001.06782) | 对冲突梯度作投影 | 当前缺乏持续强负 cosine 证据，优先级低于尺度、数据和推理诊断 |
| [Min-SNR，2023，2024 修订](https://arxiv.org/abs/2303.09556) | 平衡不同扩散噪声步的训练冲突 | 噪声步平衡与 P/Z 平衡是两条轴；不能把该策略当成时间过拟合的已验证解法 |
| [Diffusion Forcing，NeurIPS 2024](https://arxiv.org/abs/2407.01392) | 训练时覆盖独立 token 噪声水平，支持不同采样安排 | 若要异步 P/z 去噪，训练分布必须支持；这是设计启发，不是可直接替换的机械臂方法 |

相比直接换更大 Transformer，这些工作更一致地提示：**有效场景条件、可行模式覆盖、生成与优化的配合、约束恢复机制**应当一起被诊断。

## 8. 最小归因矩阵：以后获准实验时做什么

本节未执行任何实验。先用独立 validation task，固定 world/request、candidate 数、随机种子集合和最终评价；保存筛选前候选，拆分 static/self/dynamic、position/orientation、q/dq/ddq、duration 和数值失败。最终选中成功率、存在合格候选率及全候选分布同时报告。

| 顺序 | 单变量对照 | 要回答的问题 | 不能据此声称的结论 |
|---|---|---|---|
| 0 | 对齐 3cm/5°、边界/关节限制、margin、时间原点、oracle knots；核对各轮 config | 表中差距是否夹杂口径/候选丢失 | 对齐后仍差不代表已定位原因 |
| 1 | EMPTY Warehouse / EMPTY ToDrawer，再加动态 world | 问题首先发生在静态/goal 还是 timing/动态交互 | 两个场景难度不相同，需任务特征分层 |
| 2 | 同模型保存 unguided、guided、final refinement 三阶段候选 | 先验缺解，还是 guide 没修好/修坏 | unguided 差不代表完整规划器一定差 |
| 3 | 相同物理候选输入共同优化器；分别来自旧 MPD 与 JD | 强化优化能救多少，种子质量差多少 | 必须先验证 spline/时间坐标转换误差 |
| 4 | JD 固定最终空间路径，比较原 timing 与重新优化 timing；重查所有约束 | 失败是否主要由 timing 造成 | 不能给模型 teacher 路径后算正式成功率 |
| 5 | 同一 JD checkpoint，单独调 guide lr/goal ramp/末端优化预算 | 是否存在明显推理欠修正 | 增加预算的结果须单独报告耗时 |
| 6 | 同起点同 lr，同样训练量比较 λZ=1/0.3/0.1 | 空间权重是否改善物理 Pareto 前沿 | 不能用加权 loss 变小证明有效 |
| 7 | 同总样本预算：更多 world vs 更多 family vs 更多 static layout | 哪类数据最有效 | 新布局若加入训练须重新定义测试集 |
| 8 | 空间预训练→时间适配→联合微调，对比从头联合 | 训练顺序是否比容量更重要 | 阶段与训练计算量要一起记账 |
| 9 | 数据/训练配方固定，只增加空间容量或多尺度几何注入 | 结构是否确实成为瓶颈 | 不与同时增加数据的结果混作结构收益 |

公平性分两层：固定候选数/denoiser 调用预算衡量算法步骤；固定总墙钟时间衡量实际系统。JD 对每候选进行高密度验证，Phase5 验证路径不同，单独比较网络前向时间没有部署意义。多 seed 后按 task 配对比较；跨种子训练与同 checkpoint 换采样 seed 也应分开。

对当前 60 任务，可只读已有候选继续做错误分桶；如果现有产物未保存筛选前轨迹，就明确标记缺失，不能凭最终 `no_valid_trajectory` 倒推出每个候选的碰撞类型。

## 9. 对当前版本的具体取舍

**近期：优先统一评价口径，检查空间/goal 候选质量，并加强有记录的可行性修正。** 依据本表，单纯改 ranking 或继续增加同分布 world 样本都不够有针对性。保持现有 Phase5 为强工程基线，JD 先验证 EMPTY 与跨场景任务上的空间能力。

**下一轮训练：优先空间任务与静态几何覆盖，保留多世界配对，使用空间预训练和小学习率联合微调；不要把“冻结 timing head”当作已经隔离时间分支。** 若仍沿当前架构做低成本尝试，先做同 lr 的权重对照和 checkpoint 选择，z010 已经是 λZ=0.1，不应盲目再降。

**结构研究：优先静态几何编码、空间多尺度条件和可控的 P/z 连接，扩宽空间网络放在可观测容量瓶颈之后。** 如果未来目标是投稿，更有解释力的问题是：如何在保留强空间先验的同时学习 world-dependent timing，并用可验证的推理修正适应未见静态布局。要证明这点，需要上述归因矩阵，而不是从当前 1/60 推导“联合扩散不适合该问题”。

### 本次核查的关键本地材料

- `mpd/models/diffusion_models/jointdual.py`：架构、共同 k、P/Z loss。
- `mpd/models/diffusion_models/world_encoder.py`、`mpd/datasets/warehouse_joint_dataset.py`：world/task 特征及 normalization。
- `mpd/joint_training/trainer.py`：EMA、AdamW、resume/权重覆盖和 JD warm-start。
- `mpd/inference/jointdual_sampler.py`、`jointdual_guidance.py`：JD 采样、梯度与 duration 门控。
- `mpd/inference/space_time_guidance.py`、`mpd/models/diffusion_models/diffusion_model_base.py`：Phase5 更新及旧 DDIM 分支。
- `mpd/parametric_trajectory/joint_timing_codec.py`：P21/c/tau_r 的物理解码。
- `scripts/runtime/jointdual_runtime_engine.py`、`space_time_runtime_engine.py`：请求、验证、筛选。
- `scripts/benchmarks/oracle_single_plan.py`：预算覆盖和共同评价。
- `scripts/train/jointdual_eight_20261022/review.md`、`diagnostics/generalization/main-world-taur-seed20261023/analysis.md`：已有训练/泛化证据。
- `diagnostics/jointdual_inference_round1_20261025/checkpoints.json`、`data_trained_models/jointdual/jdworld_c_multi_from135k_z010/config.json` 与 `resume.json`：z010 实际训练配方。

历史设计文档有“尚未实现”的时点信息；本报告关于当前能力的结论以本次读取的代码为准。未加载 checkpoint 执行模型，未新增训练/推理结果，未将旧小样本统计混入用户本表。
