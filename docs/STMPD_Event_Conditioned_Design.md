# Event-Conditioned Spacetime MPD：面向 Warehouse 多任务的统一时空规划器

**技术路线、网络重构、数据重标注与实验计划**\
日期：2026-11-25 ｜ 建议名称：EC-STMPD / Event-conditioned JD-Kin

> 本文是研究设计，不是已实现的代码说明。现有 Route B KIN 的结构、权重和投掷结果来自此前项目描述；本次没有读取本机仓库、训练配置或原始轨迹文件。本文沿用空间 B-spline、正时间密度 B-spline、静态空间噪声先验和联合残差的抽象结构；具体张量尺寸、条件编码器和 guidance 插入点需要以实际实现为准。文中新增模型、阈值、消融和效果均为待验证方案。

## 0. 结论与决策

目标不再是为每个任务分别训练一个 Motion Planner、Throwing Planner 或 Conveyor Grasping Planner，而是训练一个**结构化工作区内的事件条件化时空运动先验**，在推理端通过可微 Cost 和事件执行逻辑实现不同任务。

建议保留整条轨迹的 rest-to-rest 表示：起点和最终相位 s=1 的关节速度、加速度均为零（若沿用当前重复端点控制点构造）；任务 ViaPoint 可以位于内部，也可以就是终点。普通到达任务使用 s_e=1；投掷、移动抓取使用 0<s_e<1。不要把所有任务的 ViaPoint 都固定为 s=1，否则非零速度事件与零速度末端直接冲突，而且丢掉释放后制动、抓取后抬升等全程约束。

建议修改静态 MPD 为**事件位置/姿态/路径切向条件化的空间先验**，不让它承担完整的物理时间预测；修改 JD 为**事件条件化的联合空间残差 + 时间去噪器**，在此层输入物理线速度/角速度。先以外部采样的相位作为条件，之后比较可优化相位和联合生成相位。不要因为能重新标注相位，就认为数据自动学到了最优事件时机。

第一版采用统一事件接口（可选条件掩码），保留可选的停车参考 Pose / Region；当目标落点或移动物体轨迹不能直接确定 ViaPoint 状态时，用候选事件条件初始化或者使用训练过的 masked conditioning，不要给网络一个随意填写的虚假条件。网络权重统一，但环境预测、夹爪动作、物体附着/脱离及验证仍需任务端提供。

最重要的研究区分：**任务泛化 ≠ 几何泛化 ≠ 接触动力学泛化**。Warehouse 单环境族可以是合理研究边界；只有在冻结权重、没有目标任务专用训练的测试中，才可声称对相应任务约束的零样本适配。不能声称是任意任务的端到端通用操作策略。

## 1. 文献依据与研究定位

| 工作 | 已有结论 | 对本项目的启发与边界 |
|---|---|---|
| [1] MPD（T-RO 2025） | 在 B-spline 控制点空间学习条件扩散先验，用任务 Cost 引导采样；讨论独立相位—时间 B-spline，并明确研究固定结构场景专门化 | 保留空间先验与推理 Cost 分工；事件条件化和可变时序是本项目的扩展，不是原论文已有能力 |
| [2] Kicki et al., CNP-B（T-RO 2024） | 以空间路径及时间缩放的 B-spline 表示约束运动，神经网络生成轨迹 | 双样条与非零运动状态约束已有先例；新意不能只来自双样条 |
| [3] Zhang, Luo, Hauser（ICRA 2012） | 规划完整轨迹，在内部经过配置—速度目标区域后返回静止；中间状态选择和加速/制动可行性相互耦合 | 是保留 rest-to-rest、允许内部事件的直接先例；其投掷规划可作为概念基线 |
| [4] ProMP（NeurIPS 2013） | 在概率运动基元中对位置、速度、ViaPoint 进行条件化 | 支持事件状态作为条件，但其高斯运动基元与本项目联合扩散不同 |
| [5] Diffuser（ICML 2022） | 用轨迹扩散先验与推理时奖励/约束适配不同目标 | 支持固定先验、切换任务 Cost 的主张，但不能仅凭这一点证明新颖性 |
| [6] HER（NeurIPS 2017） | 使用轨迹实际达到的目标重新标注经验 | 启发 achieved-event relabeling；本项目是监督式轨迹扩散训练，并非 HER 强化学习算法 |
| [7] Conveyor CTMP（RSS 2020 / IJRR 2021） | 对传送带目标进行有界时间规划/重规划，接近并跟随移动物体完成夹取 | 抓取需要时间对齐、短时跟随及闭合，不只是到达一帧位姿；本项目重点是预测式全局规划，不争夺高频控制优势 |
| [8] Dynamic Grasp and Trajectory Planning（Autonomous Robots） | 研究运动物体的自适应抓取与轨迹规划，包括任意六维运动 | 传送带抓取是已有问题；需证明统一先验和动态环境全局规划带来的实际收益 |
| [9] TossingBot（RSS 2019 / T-RO 2020） | 以解析弹道模型及学习残差完成投掷 | 保持可微弹道 Cost，实机需要独立物理验证；投掷本身不是新颖性 |
| [10] ST-RRT*（ICRA 2022） | 已知动态障碍物轨迹下进行时空采样，处理速度约束及未知到达时刻 | 普通规划任务的强基线；不直接提供指定内部速度、抓取和释放事件 |
| [11] PRESTO | 条件扩散生成运动轨迹，再进行约束优化 | 可作为学习先验 + 优化范式的参考，不是现成的动态事件规划器 |

文献支持上述组成机制，但本次检索不能证明不存在完全相同的框架。投稿前需继续针对 event-conditioned diffusion、kinodynamic intermediate-state planning、contact mode trajectory planning 和 task-conditioned trajectory diffusion 做新颖性检索。

## 2. 统一数学表示

### 2.1 保持整个动作的双 B-spline

设 Panda 关节数 n=7，空间自由控制点为 P，时间参数为 z。沿用项目时间密度约定（不是 MPD 原文的 ds/dt）：

$$
q(s;P)=\sum_i B_i(s)Q_i(P,q_s),\quad u(s;z)=\frac{dt}{ds}>0,
\qquad t(s)=\int_0^s u(\xi;z)d\xi,\quad T=t(1).
$$

$$
\dot q=\frac{q_s'}{u},\qquad \ddot q=\frac{q_{ss}''}{u^2}-\frac{q_s'u_s'}{u^3}.
$$

此处 $q_s'$ 指路径对相位的导数，不是起始关节状态 $q_s$；代码建议命名 `dq_ds`。通过正值系数或正值映射保证 u 有下界。若当前空间解码器保持 clamped spline 两端重复三个控制点，就有 $q'(0)=q''(0)=q'(1)=q''(1)=0$，且在有限正时间密度下物理速度、加速度均为零。末端姿态本身仍可以是可优化的。

对于末端或某个工具参考点 X：

$$
T_X(s)=FK_X(q(s)),\quad \mathcal V_X(s)=J_X(q(s))\dot q(s),
\quad \mathcal V_X=[v_X^T,\omega_X^T]^T.
$$

采用统一的基座坐标系、几何 Jacobian 及世界表达的线/角速度（位置 m、线速度 m/s、角速度 rad/s）。若使用 body Jacobian 或 SE(3) twist 的另一种约定，必须同步变换误差。不要直接把 RPY 的导数当作角速度。

### 2.2 ViaPoint 更准确地称为 Event / Kinematic Event

事件不仅有空间位置，还有运动状态与时间语义。可定义：

$$
e=(T_e,\mathcal V_e,s_e,m_e,M_e),\qquad T_e=(p_e,R_e).
$$

- $s_e\in(0,1]$：轨迹内部或末端的相位；$t_e=t(s_e)$ 是真正的物理事件时间。
- $m_e$：terminal/interior 类型。第一版只需这两类，不需要任务类别标签。
- $M_e$：位置、姿态、线速度、角速度等字段的有效性/约束掩码，区分“未指定”与“期望为零”。可再提供各字段容差或使用默认容差。
- $T_e,\mathcal V_e$ 是参考条件，未必全部由用户直接提供。可由候选构造器、预测器或任务几何产生。
- 起点必须保留完整关节配置 $q_s$（7 DoF），可额外使用 FK 起始位姿。只用起点末端 Pose 无法区分 Panda 的冗余 IK 分支及肘部位置。第一阶段仅支持静止起点；若之后要运动中重规划，需增加起始关节速度及对应边界结构/训练数据。

如果事件需要在某个绝对时间窗口发生，额外在 Cost 中定义 $t_e\in[t_l,t_h]$；相位不是物理时间，不能仅通过指定 s_e 来保证赶上移动物体。

事件满足任务空间位姿和速度即可，不必提前固定唯一关节目标；允许模型在多个 IK 分支中选择。如果任务只规定线速度方向或法向速度，可使用部分掩码、方向约束或集合距离，不强制完整 6D 速度。

### 2.3 三类任务统一到同一条轨迹

```text
Reach:      start(rest) ------------------------ event=goal(rest)
Throw:      start(rest) -------- release(nonzero v) ----- stop(rest)
Conveyor:   start(rest) ----- match & close ----- lift ---- stop(rest)
```

| 任务 | 事件位置 | 事件约束 | 最终状态 |
|---|---|---|---|
| 普通到达 / 动态避障 | s_e=1 | 目标位姿；零速度天然成立 | 目标位姿附近静止 |
| 投掷 | 0<s_e<1 | 可选释放位姿/速度，或仅落点集合 | 安全停车集合内静止 |
| 移动传送带抓取 | 0<s_e<1 | 与预测目标抓取位姿对齐，线速度/角速度匹配，闭合期间跟随 | 持物抬升或安全区域内静止 |
| 动态交接（后续） | 内部 | 相对位姿、相对速度及时间窗 | 由任务定义 |
| 多步骤操作（后续） | 多个有序事件 | 各事件状态及接触模式 | 安全终止 |

如果将 ViaPoint 固定为 s=1，并要求非零末端速度，必须取消旧的零速度边界，再另行规划后续制动或携物运动。这样会把全局问题拆开，并可能导致事件前可行、事件后不可行。只有当系统明确使用后续控制器接管、并具有连续边界及独立安全证明时才适合用此形式。它不是当前主方案。

建议第一版仅支持一个内部事件或一个终端事件。以后多事件使用有序相位、事件 token 序列与相应模式状态，不要在第一版把任务规划、抓取选择、语言理解全做进网络。

### 2.4 停车区域不是新的任务专用网络

可选停止参考 $T_f^{ref}$ 及停止集合 $\mathcal Q_f$ 作为统一接口。网络以区域内可达、安全的参考位姿为条件；区域几何及安全约束放在推理端。对半径 R 的球形位置区域：

$$
C_f=\big[\max(0,\|p_{ee}(1)-p_c\|-R)\big]^2.
$$

区域内零梯度，区域外产生回拉梯度。参考中心并非一定安全，应检查 IK、连杆碰撞、姿态与关节限位；全程制动和停止后一定时间内的动态安全也必须独立验证。移动抓取任务的停止集合还应要求物体被带离传送带，不可仅约束空夹爪。

Reach 可以复用事件位姿作为停止参考；Throw/Conveyor 允许用不同的停止参考或可选 mask 取消参考。没有停车参考时，模型必须在训练中见过该字段缺失，不能直接把 Pose 置零。建议先保留参考（可选掩码），等事件先验稳定后比较完全自由终点。

## 3. 静态 MPD 应如何修改？

### 3.1 为什么不直接把 ViaPoint 的完整物理速度交给静态 MPD？

静态空间先验只生成 P，不生成物理时间。如果给定任务空间速度 $v_e^*$，它应满足：

$$
J_p(q(s_e))q'(s_e)=u(s_e)v_e^*.
$$

左侧是路径切向（m/单位相位），右侧需要未知的时间密度。物理速度包含方向与大小，方向主要影响几何，大小与时间参数共同决定。静态轨迹若原本仅是路径或使用任意固定 T，并没有可信的物理速度分布。因此不应默认静态 MPD 可以仅靠 P 学会正确速度幅值。

方向条件是近似几何提示，而非精确速度约束。若用完整 twist 方向，应先按特征长度缩放角速度，避免把 m/s 和 rad/s 直接相加归一化。零速度时方向无定义，必须使用 mask；在 s=1 时不应要求非零路径切向。

### 3.2 推荐的静态条件与输出

$$
c_S=(q_s,T_e,\hat d_e,M_S,s_e,m_e,T_f^{ref},M_f),
\qquad \epsilon_P^S=B_\phi(P_k,k,c_S).
$$

其中 $\hat d_e$ 优先定义为事件处末端线速度方向（或由路径导数取得的几何方向），必要时扩展到尺度归一后的 twist 方向。$M_S$ 负责未指定字段。另可测试路径切向本身作为条件，但其幅值依赖相位参数化，不建议初期硬编码。静态层先保留原 temporal U-Net 主干、控制点解码器、扩散噪声调度；仅改变 context encoder / FiLM 适配。建议使用原有 position + flattened rotation matrix 以方便复用，后续再比较 6D rotation 表示，注意 rotation 输出并未直接回归。

主要改动：

1. `goal_pose` 语义改为 `event_pose`，并增加可选 `stop_pose`，而不是直接用内部事件替换末端硬边界。
2. `event_phase` 用标量+小型 MLP 或 Fourier feature 编码；与 diffusion timestep k 分开。可为每个控制点 token 附加相对事件相位（如 Greville abscissa 减 s_e），作为定位提示，需用消融确认价值。
3. 事件位置/姿态/方向分别编码，拼接 mask，保持缺失条件可区分。单事件无需新建复杂 Transformer。
4. 保留首末端 rest-to-rest 解码，不把内部事件配置写进最后控制点。内部位姿一般不能通过固定单个控制点精确保证；需要 Cost 或约束投影。
5. 用旧静态权重初始化主干，新条件输入分支采用小或零初始化，使 terminal、全 pose、有旧 goal 时初始行为接近原模型；随后重新训练或微调。输入归一化沿用旧权重定义，新增字段单独标定。

三个静态层对照：

- S0：旧 MPD，仍以安全停车中心为 Goal；事件只由 JD 和 Cost 处理。是最低成本的保守基线。
- S1（推荐）：旧主干初始化，训练事件位姿 + 相位 + 方向 + 可选停止参考条件。
- S2：静态层也读取真实速度幅值，但必须使用经可靠时间标定的数据；用于检验速度幅值是否提供额外有效信息，不预设它一定更好。

若只训练静态层增加事件位姿/方向，不需要从零生成 Throwing 数据；只需从旧静态轨迹提取事件状态。静态环境先验仍是针对原 Warehouse 几何的先验，不因此变成跨静态环境模型。

### 3.3 可选的事件投影，不作为第一版必需项

固定 s_e 时，关节空间线性 ViaPoint $q(s_e)=q_e$ 可写为 $A(s_e)P=b$（需扣除固定边界控制点的贡献），可对控制点实施最小范数投影。若任务是 FK 位姿和速度的联合约束，则是非线性问题；可局部用 DLS/SQP 等在 $(P,z)$ 上投影，而非直接修改一帧关节角。每次投影后需重新验证碰撞和动力学。首轮先用软 Cost + 独立验收，避免将求解器改动与网络重构混在一起。

## 4. JD 残差网络的修改

### 4.1 条件化联合去噪（首选）

保留现有结构的核心：冻结空间先验先计算 epsilon，再作为联合网络的输入和残差基准。新的任务条件：

$$
c_J=(q_s,T_e,\mathcal V_e,M_e,s_e,m_e,T_f^{ref},M_f).
$$

$$
\begin{aligned}
\epsilon_P^S&=B_\phi(P_k,k,c_S),\\
(\Delta\epsilon_P,\epsilon_z)&=D_\theta(P_k,z_k,k,\epsilon_P^S,c_J),\\
\hat\epsilon_P&=\epsilon_P^S+\Delta\epsilon_P.
\end{aligned}
$$

静态层不直接预测时间，JD 层负责物理速度幅值与路径形状的联合协调。保持现有联合网络的主干/时空 fusion 机制，增设 event context encoder，分别注入空间和时间 token。若当前代码的具体输入不含 P_k/z_k 的显式拼接，而是经内部编码器处理，按现有实现接入，不必改变整体接口。

```mermaid
flowchart TD
  A[起始关节状态 + 事件位姿 + 方向 + 相位 + 停车参考] --> B[Event-conditioned Spatial MPD]
  P[带噪空间控制点 P_k] --> B
  B --> C[冻结空间噪声 epsilon_S]
  P --> D[Joint Residual Denoiser]
  Z[带噪时间参数 z_k] --> D
  C --> D
  E[事件物理 twist + 有效字段 mask + 相位 + 参考停止位姿] --> D
  D --> F[空间噪声残差 Delta epsilon_P]
  D --> G[时间噪声 epsilon_z]
  C --> H[空间噪声相加]
  F --> H
  H --> I[空间与时间反向扩散]
  G --> I
  I --> J[任务 Cost Guidance + 事件相位优化]
  J --> K[完整轨迹与事件时刻]
  K --> L[独立可行性验证与执行事件]
```

训练时 P/z 的前向噪声与原 JD 使用的调度兼容；静态先验读取相同的 P_k、同一尺度的噪声标签和对应的 k。若静态层与 JD 的 normalization 或噪声调度不同，须在残差相加前显式统一。冻结静态层并 stop-gradient，避免训练时空间先验和残差基准共同漂移。

基础训练损失：

$$
L=w_P\|\epsilon_P-(\epsilon_P^S+\Delta\epsilon_P)\|^2
+w_z\|\epsilon_z^{gt}-\hat\epsilon_z\|^2.
$$

可在低噪声重建 $\hat P_0,\hat z_0$ 后增加归一化、mask-aware 的事件位姿与速度辅助 Loss，比较是否改善条件遵循。不要在高噪声的原始 P_k 上直接做物理状态 Loss；也不要让辅助 Loss 权重过大而牺牲生成分布。先用原有噪声预测 Loss 作为对照。

## 5. 相位的两条路线：外部采样还是联合生成？

### 5.1 路线 A：相位作为条件（首版）

训练学习 $p_\theta(P,z\mid c,s_e)$。数据每条轨迹可以选内部相位或 s_e=1；静态与 JD 使用同一相位定义。

推理普通 Reach：s_e=1 固定。动态事件：批量采样若干 interior 相位，例如 0.35、0.50、0.65、0.80（仅示例，实际从数据统计与任务可行性决定），每个相位分配同等或自适应数量候选。总候选数与旧 64-candidate 预算一致，不额外乘四倍。必要时根据事件状态、可达性、预测时间窗预筛选。最后依据完整可行性而非落点最低 Cost 选择结果。

优点是简单、可控、可公平做消融，静态先验与 JD 的条件语义一致。缺点是需要外部采样，可能错过窄可行相位区间。不能把 s_e=1 与内部相位一起用无边界连续随机数表示，终点是独立的离散质量点。

### 5.2 路线 A+：相位条件初始化 + 后期联合优化

对于内部事件，令 $s_e=s_{min}+(s_{max}-s_{min})\sigma(\beta)$。在后期 clean guidance 中优化 $(P,z,\beta)$，通过可微 B-spline 连续求值和 FK/Jacobian 获取梯度。

$$
\frac{dt_e}{ds_e}=u(s_e),\qquad \frac{dp_e}{ds_e}=J_p(q(s_e))q'(s_e).
$$

速度梯度需要 Jacobian 对关节的变化、路径二阶导数及时间密度导数。检查 spline basis 是否使用固定索引、detach 或不可微 lookup。若碰撞/附着模式用硬 `s < s_e` 掩码，则对相位通常无法提供正确梯度；可分段重新采样积分区间，或者在优化时用平滑门控，最终用真实硬事件和密集检测验收。

重要区别：若在每个反向扩散步骤中修改 s_e，条件分布也改变了。第一版只在最后 clean refinement 更新 s_e，或者每次更新后重新计算两个网络的条件输出；不要在改变相位后继续使用旧条件下缓存的 epsilon。可用相位信赖域限制变化。这是启发式 guided planning，不是保证精确后验采样。

### 5.3 路线 B：相位作为联合生成变量（后续）

学习 $p(P,z,s_e\mid c)$，而不是 $p(P,z\mid c,s_e)$。对于内部事件，先把 s_e 映射到无界或归一化标量 beta，再扩散，最后映射回有效范围。采用 event mode：terminal 时确定 s_e=1；interior 时预测 beta。当前任务类型可由用户明确指定，不必额外学习 mode 分类。

建议先实现更简单的因子分解：

$$
p(P,z,s_e\mid c)=p(s_e\mid c)\,p(P,z\mid c,s_e).
$$

用相位分类（若干 bins）或连续混合分布模型采样，再复用路线 A 网络；这是可学习的相位提议，不是完整 joint diffusion。和均匀采样比较收益后，再考虑联合 beta 去噪：

$$
(\Delta\epsilon_P,\epsilon_z,\epsilon_\beta)=D_\theta(P_k,z_k,\beta_k,k,\epsilon_P^S,c).
$$

联合模型必须解决 frozen spatial prior 的条件：S1 训练时看的是干净 s_e，联合推理时不能直接给它噪声 beta_k。可先让独立 phase head 提供估计的 clean phase，并以同样的 noisy/estimated-phase 机制训练残差网络；或者使用对 phase mask/dropout 鲁棒的静态先验，在联合去噪中使用 phase-free 空间预测。也可将静态模型显式训练为接收噪声相位及 diffusion timestep，但会进一步改变预训练分布。不要把 clean phase 作为训练期特权信息而推理时替换成不可靠预测。

联合相位 Loss：$L_B=L+w_\beta\|\epsilon_\beta-\hat\epsilon_\beta\|^2$（只对 interior 样本有效）。须处理端点质量、beta 数值饱和、损失尺度和事件标签分布。普通到达 s_e=1 不参与 beta 回归或扩散。

### 5.4 为什么旧数据不能自动学会最佳释放/抓取相位？

若训练时人为均匀采样 s_e，再根据该 s_e 提取 achieved event，那么生成模型学的是**该采样规则下的事件分布**。它可以学到“在这个位姿和速度条件下，哪些相位与数据较一致”，却不会凭空知道什么时候投掷最鲁棒或什么时候传送带物体可抓。任务收益和预测障碍物条件若只在推理 Cost 中出现，相位仍需要推理筛选、优化。联合学习的优势应实证为较好的提议、较少优化或较高成功率，而非宣称学到了任务最优时机。

因此优先级：A > A+ > 学习 phase proposal > 全联合 B。若 A/A+ 已达到高质量结果，B 可以作为可选研究分支，不必为了模型复杂度而做。

## 6. 旧数据重新标注：如何训练而不重新生成全部数据

### 6.1 原始轨迹重标注流程

对旧静态空间数据、动态 STRRT 专家数据分别执行。优先使用原始轨迹的可靠时间戳与已拟合的双样条，而不是在稀疏 waypoint 之间用不稳定差分计算速度。

```python
# 伪代码：并非现有项目的真实 API
for trajectory in trajectories:
    P, z, q_start = decode_or_fit(trajectory)
    # 同一原始 trajectory_id 必须始终属于同一个 split
    for s_e in sample_event_phases(trajectory):
        q, dq_ds = spatial_eval(P, s_e)
        pose_e = fk(q)
        tangent_e = jacobian(q) @ dq_ds
        if has_valid_physical_time(trajectory):
            u = time_density_eval(z, s_e)
            twist_e = tangent_e / u
        else:
            twist_e = None  # 仅用于静态层几何训练
        yield {
            'trajectory_id': trajectory.id,
            'q_start': q_start,
            'P': P, 'z': z,
            'event_pose': pose_e,
            'event_tangent': tangent_e,
            'event_twist': twist_e,
            'event_phase': s_e,
            'event_mode': 'terminal' if s_e == 1 else 'interior',
            'stop_pose': fk(spatial_eval(P, 1)[0]),
            'masks': valid_fields(...),
        }
```

注意：旧数据的 start-goal context 可能记录的是要求达到的目标位姿，而实际 FK 存在残差。应保留原目标及实际达到状态两者；事件重标注使用真实解码达到的状态，原始 Reach replay 则保持原任务定义和验收标准，以防不知不觉将老任务改容易。

静态数据若原先采用固定虚拟时间 T，只能说明路径形状，不应将这种任意时间标定出的速度幅值当作真实运动速度。JD 训练用经过真实时间重建、速度/加速度与动态碰撞验证的 STRRT 轨迹。若轨迹是后拟合的双样条，需要确认拟合后并未破坏其动态可行性。

### 6.2 一个核心风险：重标注只增加标签，不增加运动覆盖

普通 rest-to-rest 轨迹虽然包含许多中间非零速度状态，但不必然包含高质量挥臂、长时间匀速跟随、抓取接近方向、携带物体后的可行运动。重标注得到 N×K 条记录并不等于 N×K 条独立运动轨迹。

先做覆盖率诊断：

| 统计量 | 目的 |
|---|---|
| event phase / physical event time / total duration | 判断可学习的相位分布、时间窗与制动余量 |
| 末端位置、姿态及对应速度方向 | 判断任务条件空间是否有数据覆盖 |
| 线速度、角速度的分位数及联合分布 | 检查目标任务所需速度是否位于训练支持集 |
| 按 event pose 分桶的速度覆盖 | 避免全局速度范围看似充足，但局部位置无可行速度 |
| 事件前后路径长度、加速度、jerk、最小 clearance | 检查前后运动可行性、退化与拟合问题 |
| 停车参考与事件位姿之间的距离/相对方向 | 判断是否存在足够的后续动作多样性 |

对同一条 q(s) 进行不同时间缩放可扩展物理速度覆盖，但在动态环境中重新定时后必须重新检查障碍物碰撞、速度和加速度约束；不能直接把 time-scaled trajectory 视为新专家解。可先在静态环境进行可行 retiming，并通过筛选得到更丰富的通用内部速度约束数据。不要直接用全局随机旋转、平移增强破坏 Warehouse 的几何一致性。

### 6.3 采样与数据划分

- 建议初轮每条轨迹每个 epoch 动态抽取一个或少数事件，而非离线复制大量相同 P/z。保留 terminal 样本及旧 Reach replay，防止灾难性遗忘。
- 第一轮可尝试 terminal/interior 约 1:1、内部相位按分桶均衡抽样；这是建议初值，不是最佳比例结论。根据原数据速度统计、Reach 性能和 interior 约束覆盖调参。
- 避免内部样本几乎全部来自近终点低速区。对非零速度方向、速度幅值和空间位置进行联合分层抽样；保留近零速度内部事件以免误把“内部”与“高速”画等号。
- **先按原轨迹划分 train/val/test，再重标注。** 同一条轨迹的不同 s_e、同一 start-goal/障碍随机实例的高度相似变体、retiming 变体不能跨 split 泄漏。可按场景实例、任务 seed 分组。
- 停车参考如果始终等于解码末端，会使自由终点分支没有学习机会；使用独立随机 mask，并比较可选的区域内参考扰动。扰动参考必须与真实允许集合一致，不能任意改动条件后仍把原轨迹标成满足该条件。
- 不要把投掷/传送带任务的真实对象结果当作普通运动轨迹的已实现标签。旧数据只具有已达到的机器人运动学事件；没有真实释放、闭合、滑移、载荷变化等监督。

### 6.4 为“只在推理端换 Cost”训练可选条件

如果训练永远要求给定完整 event pose 和 twist，那么用户只提供落点或传送带轨迹时，网络没有完整条件。这是统一规划器的主要接口问题，而不是简单的 Cost 设计问题。

推荐训练时对整个事件字段组进行独立或组合 dropout，并使用明确 mask：full pose + twist、pose only、position + direction、event unknown、stop only 等。不要把缺失速度填成零并当成真实速度。保留 q_start、事件类型及需要的相位条件。对缺失字段，用 learned null embedding 或标准化后零值+mask；网络应在训练时真正见过相应组合。若采用 CFG，条件/无条件的额外预测开销需要计入；第一版不必使用 CFG。

推理有两种统一模式：

- **强条件模式**：给定明确的 ViaPoint 状态（例如 Reach 目标、已求出的抓取截获候选或释放候选），由条件先验提高可行轨迹概率，再由 Cost 精修。
- **弱条件模式**：事件 Pose/速度未知，先验只接收已知部分、停止参考与相位；使用 landing 或相对运动 Cost 决定真实事件。可以通过多个候选条件生成不同初值，但任务真正要求自由时，不宜继续用强参考误差 Cost 锁定这些初值。

相位及事件参考是 proposal 时，最终结果可以离开参考，但幅度过大可能脱离先验分布。应记录这种偏离，并与直接弱条件模式比较。**同一个网络同时支持两种模式**才是比简单改名 Goal -> ViaPoint 更完整的设计。

## 7. 推理端统一 Task Cost 与执行接口

### 7.1 通用目标

$$
\min_{P,z,s_e}\quad C_{task}+C_{robot/world}+C_{kin}+C_{terminal}+C_{duration}+C_{smooth}.
$$

优先将障碍物预测和任务特定物理留在可微 Cost / 验证端，不强制输入环境或任务类别到生成网络。这样可以在不重新训练的情况下更换障碍物形状、任务约束和物体几何。若以后加入环境 context，必须另外评估对静态环境泛化的作用；不是本次重构必须项。

建议定义统一 `TaskSpec`：

```text
RobotState: q_start, optional dq_start
EventProposal: mode, phase, pose, twist, masks, reference frame
TerminalSpec: reference_pose, allowed_region, required_rest
WorldPrediction: static geometry, dynamic geometry/trajectory, absolute time origin
TaskCost: differentiable cost(P, z, phase, world, task_parameters)
EventExecutor: close/open/attach/detach rules and timing
Validator: task success, collision, kinematics, dynamics, event mode, post-event safety
```

所有任务都返回同样的时空轨迹与事件元数据。`EventExecutor` 是任务特定执行逻辑，不能通过单纯 Cost 替代夹爪接触或物体状态变化。一个运动规划器也不是完整 TAMP；抓取检测、目标选择、对象预测可由视觉模块提供。

### 7.2 Reach / 普通 Motion Planning

$$
s_e=1,\quad C_{reach}=w_p\|p_e-p_g\|^2+w_R\|\log(R_gR_e^T)^\vee\|^2.
$$

零速度、加速度由边界结构保证。严格目标关节配置若已知可用硬边界；对末端位姿目标保留统一容差及必要 IK/约束投影。比较新模型在旧 Warehouse、Drawer、Three Pillars 测试集上的退化，不能用新增事件任务性能掩盖原能力下降。

### 7.3 Throwing / 释放事件

已有 smoke test 使用原权重、释放位置与三维速度 Cost，在 3 个近目标任务中有 2 个全程通过；其中理想落点误差约 5.7/3.8 mm，第三个候选虽落点接近但停车误差超容差。它是重要的局部引导证据，不是完整物理投掷成功率。

可选两种任务模式：

- 指定 release pose/velocity 的中间状态 Cost，验证事件条件遵循能力。
- 只给目标容器，使用可微理想弹道模型的落点/目标区域距离 Cost，释放状态自由选择；使用弱条件或候选参考，不固定唯一释放速度、位置。保持物理可行性、全程碰撞、释放后制动、目标区域合理性验证。

规划器统一从解码轨迹计算工具/名义物体质心的运动状态。抓持偏移由刚体变换定义；真实分离状态不一定等于名义 TCP 状态。不能用理想落点作为独立物理执行成功的证据。先使用 Isaac Sim 刚体接触释放验证，再按需考虑释放时间不确定性和独立物理标定；无需改变主网络。

规划时的持物几何、释放后的物体几何和飞行碰撞是不同模式。碰撞 Cost 与最终 validator 必须按事件时刻切换，检查物体和机械臂及环境的碰撞；目标容器的允许接触单独建模。物理仿真应在封闭、无人员的低能量环境进行，真实投掷不得把人员或设备作为测试障碍。

### 7.4 Conveyor Grasping / 移动抓取事件

由相机、标定和跟踪估计物体未来位姿 $T_O(t)$。对于目标物体上的抓取变换 $T_{OG}$：

$$
T_G^*(t)=T_O(t)T_{OG}.
$$

在真实事件时刻 $t_e=t(s_e)$ 比较末端和目标抓取位姿，而不是比较某个与 t_e 无关的静态 pose。

设物体中心位置、线速度、角速度为 $p_O,v_O,\omega_O$，抓取点世界偏移为 $r(t)=R_O(t)r_{OG}$。固定物体坐标系下的抓取变换时，抓取点的速度：

$$
v_G^*(t)=v_O(t)+\omega_O(t)\times r(t),\qquad \omega_G^*(t)=\omega_O(t).
$$

若物体纯平移，$\omega_O=0$，线速度直接等于传送带速度。对旋转或偏心抓取，不能简单只匹配质心线速度。

$$
\begin{aligned}
C_{match}=&\ w_p\|p_{ee}(s_e)-p_G^*(t_e)\|^2
+w_R d_R(R_{ee}(s_e),R_G^*(t_e))^2\\
&+w_v\|v_{ee}(s_e)-v_G^*(t_e)\|^2
+w_\omega\|\omega_{ee}(s_e)-\omega_G^*(t_e)\|^2.
\end{aligned}
$$

这正是用户提出的“夹爪与物体相对静止 Cost”的严格定义。相对静止是相对位姿变化接近零，不是要求机械臂自身速度为零。对非旋转传送带可暂时简化为位置、姿态、线速度匹配。

但**一个瞬间相对速度为零不足以保证抓取成功**。夹爪闭合有持续时间，建议添加从接触/闭合开始到可靠附着的一小段 tracking window：

$$
C_{track}=\frac1K\sum_{j=1}^K C_{match}(t_e+\delta_j),
\quad \delta_j\in[0,\Delta t_{close}].
$$

根据 $t(s)$ 反求相位并在物理时间上比较目标。明确 s_e 对应闭合开始还是抓牢完成；第一版定义为闭合开始，附着发生在后续经过验证的时刻。抓取前目标通常是碰撞对象，闭合时仅允许指定夹爪接触，附着后更新携物碰撞几何，抬升应避免再次碰撞传送带和邻近物体。实际闭合成功需要仿真/传感器验证，不由 Cost 自动保证。

如何提供 context：从预测的目标可达时间窗口内提议若干截获时间 t_c，计算 $T_G^*(t_c),\mathcal V_G^*(t_c)$，并与候选相位匹配；可额外使用 $|t_e-t_c|^2$ 作为强候选时间约束，或仅用真实动态匹配 Cost 允许时刻变化。若让 t_e 自由优化，不能继续使用与旧 t_c 不一致的强位姿约束。最终以实际 t_e 和目标轨迹评价。

规划耗时约 0.7–1 s 是此前给出的近似推理量级，不是本方案实测。传送带任务必须用绝对场景时间对齐视觉观测、规划延迟和实际轨迹启动时刻；目标须在规划结束后仍具有可行截获窗口。先做速度可预测、视野足够长的低速传送带。快速、不可预测的目标需要独立的局部跟踪/安全控制，不能仅靠 ST-MPD 每秒重规划。

### 7.5 其他共享工作区任务

另一个正在运动的机械臂可通过已知未来关节轨迹 + FK 转换成逐时刻连杆几何，对当前机器人施加同一个动态碰撞 Cost；任务仍可用普通 Reach 或内部抓取事件定义。不需要新的 task-specific 网络。若双方都要改变轨迹，则变成更难的耦合多机器人规划，暂不纳入本项目核心范围。

## 8. 推荐实验：先验证统一表示，再做任务 Demo

### E0：数据和表示验证（必做，最先执行）

1. 从旧数据中随机选择多个 s_e，检验 FK、twist、时间积分、样条求导与有限差分一致性。检验首末端零速、零加速度是否保持。
2. 统计第 6 节速度、位置、相位、停止构型联合覆盖，判断 Throw/Conveyor 所需事件分布是否落在旧数据支持范围。
3. 用 held-out 专家轨迹的真实事件作为条件，测试可恢复事件状态的程度。这是受控可行性测试，不等于独立新任务泛化。
4. 以与测试专家完全独立的任务目标、时间窗口和环境变体做后续测试，不从该任务的一条现成可行轨迹附近直接生成所有目标。

### E1：无需重训的当前模型基线

保留 Route B KIN τr 300k 原权重。统一 Event Cost、可选安全停车区域、相位提议、全程 validator。分别运行 Reach、内部位姿+速度、Throw、Conveyor 仿真。结果用于判断普通 start-goal 先验究竟缺少哪些运动模式，而不是假定需要重训。

### E2：重标注训练与核心架构消融

| 模型 | 空间层 | JD 层 | 相位 | 研究问题 |
|---|---|---|---|---|
| M0 | 旧空间先验 | 旧 JD | 固定/外部 | 只加 Cost 的基准 |
| M1 | 旧空间先验 | Event-conditioned JD | 外部 | JD 单层条件化是否足够 |
| M2 | Event pose + phase | Event JD | 外部 | 静态层事件位姿条件化的收益 |
| M3 | M2 + tangent direction | Event JD | 外部 | 几何切向信息是否改善速度状态可行率 |
| M4 | M3 + optional physical speed | Event JD | 外部 | 物理速度幅值是否也有益于空间层 |
| M5 | 与 M3 相同 | 独立时间/空间先验（F2C 结构） | 外部 | 联合时空残差的独立贡献 |
| M6 | 无冻结先验，匹配数据与模型预算的直接 joint denoiser | — | 外部 | 残差复用空间先验的独立价值 |

每次修改静态层后，应重新适配或训练 JD 残差，因为 epsilon baseline 分布已变；不能默认旧 JD 对新的 B_φ 输出仍适用。M1 和 M2–4 共享相同的事件训练数据，尽量控制参数量、训练步数和候选预算；M0 是零样本基准，训练资源不同应如实报告。每个版本同时报告旧 Reach benchmark 与新增 interior-event benchmark。

### E3：相位消融

| 策略 | 初始化 | 优化 | 对照意义 |
|---|---|---|---|
| P0 | 固定一个内部相位 | 只 P,z | 原始基线 |
| P1 | 多相位采样 | 只 P,z | 多模态事件提议的收益 |
| P2 | 多相位采样 | P,z,s_e | 梯度调整事件相位的收益 |
| P3 | 学习相位提议 p(s_e|c) | 可选 refinement | 学习 proposal 能否代替均匀采样 |
| P4 | 联合扩散 P,z,beta | 可选 refinement | 相位与轨迹联合生成是否必要 |

保持总候选数 64（或另设等预算曲线）、相同种子、相同成本权重与验证。记录总 wall-clock、网络调用次数、Cost/FK 计算量；比较分相位成功率、释放/抓取时刻分布、候选多样性及最差相位表现。先完成 P0–P2，只有其明显不足才优先做 P3/P4。

### E4：事件条件泛化（不使用任务专用训练数据）

- 同一 Warehouse 内终端目标、内部 pose only、内部 pose+非零 twist 三种通用约束。
- 部分约束与自由条件：给定 position 不给 rotation、给方向不要求速度幅值、只给任务 Cost 不给 event pose。
- 事件时间窗、静态障碍物新布局、动态障碍物速度与相位变化分别测试。将任务泛化和几何 OOD 分开，避免混淆。
- 新任务以固定权重测试。若后续加入目标任务专用轨迹微调，应另标为 few-shot/task adaptation，不与 zero-shot 结果混报。

### E5：三个主要 Demo（使用同一最终权重）

| Demo | 核心设计 | 体现 ST-MPD 的优势 | 关键对照 |
|---|---|---|---|
| Reach / shared workspace | Warehouse 或柜体中，另一机械臂沿已知轨迹运行；改变其初始相位 | 空间与时间协调、未来碰撞与全局通过时机 | ST-RRT*、SI-RRT、F2C、Phase5 |
| Throwing | 仿真中指定收集容器，安全停止区域，运动前后约束及环境障碍；先使用可重复的低能量对象 | 内部非零速度事件 + 空间时间联合，推理新任务 Cost | 固定相位、仅空间/时间引导、分阶段投掷规划、同 Cost 优化器 |
| Conveyor grasping | 可预测低速传送带，静态几何和移动障碍物，预定目标窗口；夹爪匹配移动物体并完成夹取/抬升 | 目标位姿随时间变化，时间匹配、速度匹配与事件后运动 | 固定截获时间+规划、路径后 retiming、相对速度 Cost ablation、经典截获/跟踪方案 |

建议先让三个任务共享相同的 Warehouse 静态几何、机器人和常规安全约束；只替换任务目标、Cost 和事件执行逻辑。然后单独改变动态环境，形成清楚的因果对照。不要为每个 Demo 重新调整网络权重或不透明地手调全部通用 Cost。任务本身必要的单位/容差可以不同，但应记录配置与参数选择依据。

### E6：公平评价与论文验收

主要指标：

- 任务级成功率：一个任务的整条轨迹可行并且事件目标和事件后行为满足验收才算成功；报告候选级可行率作为补充。
- 事件状态误差：位置、旋转角、线速度、角速度、事件时刻；掩码字段不计入误差。Throw 用理想落点与独立物理成功率分别评价；Conveyor 用闭合区间相对位姿/速度、真实抓取及抬升成功率。
- 全程约束：关节限位、速度/加速度/必要力矩约束、静态及动态碰撞、自碰撞、携物/释放模式、停车安全。
- 计算效率：同一硬件、候选预算，包含前处理、IK/事件提议、去噪、guidance、验证、后处理；报告首个有效解时间、实际平均/P95/P99 以及 success-vs-budget。避免把 20 秒搜索上限直接当所有成功任务的实际耗时。
- 运动质量：时长 T、事件时刻 t_e、smoothness、最小 clearance、终点误差及失败原因分布。
- 对每个主任务及环境用独立测试集，先 30–60 例探索，再根据差异和方差扩充。相同问题采用配对统计、置信区间或配对 bootstrap；多 seed 与任务级划分，不把同任务的 64 候选当作 64 个独立任务。

关键基线不仅是 ST-RRT*/SI-RRT。两者的标准版本并不直接提供内部速度和抓取/释放事件，因此不能直接拿普通目标成功率当作投掷对照。新增任务必须有至少一个**接受相同事件约束、同样安全验证、相同计算预算**的基线，例如随机/静态先验初始化的直接双样条优化器、分阶段空间路径+retiming、事件状态提议+加速/制动拼接。这样才能证明联合扩散先验而不仅是 Cost 本身有价值。

## 9. 实现优先级与停止条件

| 阶段 | 改动 | 进入下一阶段的判据 |
|---|---|---|
| A | 当前模型统一 EventSpec、terminal region、单事件 phase sampling 与 validator | 三类任务在理想/基础仿真中有可诊断的可行或失败结果，Reach 不被改变 |
| B | 数据重标注、可选条件 mask、S1 静态先验微调 + JD 重训 | held-out interior event 达标率提高，原 Reach 性能没有不可接受退化 |
| C | 方向/物理速度层级消融、P1/P2 相位策略 | 能确认哪个层级的条件真正提高了联合空间—时间可行性 |
| D | 相位 proposal 或联合 phase diffusion（可选） | 在等候选/耗时预算下显著优于外部采样；否则保留简单方案 |
| E | 三种任务同一权重的独立场景验证，物理仿真和真实系统评估 | 任务级成功与计算优势成立，失败归因清晰，动态风险受到独立监测 |

如果 B 阶段旧数据重标注的速度覆盖不足，不要立即分别训练三个专用模型。优先补充少量**通用内部状态约束**的数据：随机可行位置、速度方向/大小、时间窗口、安全终止，使用约束优化或搜索生成完整 rest-to-rest 轨迹。这样新增数据仍然服务统一事件先验，而不是向网络泄漏某个目标任务的完整演示。若目标任务本质依赖特殊接触技能，承认当前运动学先验的范围边界，另建物理执行层即可。

## 10. 论文结构建议

候选标题：*Event-Conditioned Spatiotemporal Diffusion for Multi-Task Motion Planning in Structured Dynamic Workspaces*。

推荐三项相互支撑的贡献：

1. 统一的内部/终端运动学事件表示：完整双 B-spline、位姿与 twist、可变事件相位、可选停止集合；通过统一的可微任务接口描述不同操作。已有 ViaPoint/动态中间状态研究应明确引用，不能声称首次提出中间状态。
2. 空间先验与时空残差的分工：静态层学习事件相关空间运动形状，JD 学习物理时间与速度耦合；利用原普通规划数据的 achieved-event relabeling 训练，评估数据效率、冻结先验和联合去噪的实际收益。
3. 固定权重、多任务推理：在已知或可靠预测的动态环境中，用不同 Cost 和事件执行规则验证 Reach、Throw、Conveyor 三类任务。突出完整动作而非只验证事件瞬间；报告零样本任务泛化、空间 OOD 的边界、物理仿真到实机差距。

论文实验顺序：原始动态 motion planning benchmark → 内部状态约束基准 → 相位和架构消融 → 三类 Demo 与物理验证。如此投掷、传送带不再是三个松散的网络，而是统一方法的三个任务接口。如果重标注训练没有改善复杂任务，当前已有 JD-Kin 仍可独立作为一般时空规划成果；不要为追求“通用”而牺牲已经验证的主线。

**不建议使用的主张**：通用性覆盖任意环境和任意任务；自动学会抓取和投掷动力学；保证全局最优或安全；相位是数据自动推导的最优事件时刻；仅凭可微 Cost 就能真实抓取；任意新的目标任务都不需要数据。上述均需额外证据。

## 11. 文献与代码入口

以下链接是本次检索的公开来源；文中方法设计是基于这些工作与项目现状的综合建议，并非对应论文直接实现。检索日期：2026-11-25。

1. Carvalho et al., *Motion Planning Diffusion: Learning and Adapting Robot Motion Planning with Diffusion Models*, IEEE T-RO 2025. [HTML 全文](https://arxiv.org/html/2412.19948v3)，重点 III-E、III-F、V；[DOI](https://doi.org/10.1109/TRO.2025.3593109)。
2. Kicki et al., *Fast Kinodynamic Planning on the Constraint Manifold With Deep Neural Networks*, IEEE T-RO 2024. [论文](https://arxiv.org/abs/2301.04330)；[CNP-B 代码](https://github.com/pkicki/cnp-b)。
3. Zhang, Luo, Hauser, *Sampling-based Motion Planning With Dynamic Intermediate State Objectives: Application to Throwing*, ICRA 2012. [实验项目与摘要](https://motion.cs.illinois.edu/throwing/)；[论文](https://motion.cs.illinois.edu/papers/ICRA2012-Zhang-throwing.pdf)。
4. Paraschos et al., *Probabilistic Movement Primitives*, NeurIPS 2013. [论文入口](https://proceedings.neurips.cc/paper_files/paper/2013/hash/e53a0a2978c28872a4505bdb51db06dc-Abstract.html)。
5. Janner et al., *Planning with Diffusion for Flexible Behavior Synthesis*, ICML 2022. [PMLR](https://proceedings.mlr.press/v162/janner22a.html)；[项目](https://diffusion-planning.github.io/)。
6. Andrychowicz et al., *Hindsight Experience Replay*, NeurIPS 2017. [论文入口](https://proceedings.neurips.cc/paper_files/paper/2017/hash/453fadbd8a1a3af50a9df4df899537b5-Abstract.html)。仅作为重标注思想的参考。
7. Islam et al., *Provably Constant-time Planning and Replanning for Real-time Grasping Objects off a Conveyor Belt*, RSS 2020 / IJRR 2021. [RSS](https://www.roboticsproceedings.org/rss16/p025.html)；[扩展版](https://arxiv.org/abs/2101.07148)。
8. *Dynamic grasp and trajectory planning for moving objects*, Autonomous Robots. [论文](https://link.springer.com/article/10.1007/s10514-018-9799-1)。
9. Zeng et al., *TossingBot: Learning to Throw Arbitrary Objects with Residual Physics*. [项目](https://tossingbot.cs.princeton.edu/)。
10. Grothe et al., *ST-RRT*: Asymptotically-Optimal Bidirectional Motion Planning through Space-Time*, ICRA 2022. [论文](https://arxiv.org/abs/2203.02176)。
11. *PRESTO: Fast Motion Planning Using Diffusion Models Based on Key-Configuration Environment Representation*. [项目](https://kiwi-sherbet.github.io/PRESTO/)。
12. *Grasping on Time: A Time-Controlled Dynamic Grasp Planning With Limited Jerk and Online Adaptation for Moving Objects*, 2026. [IEEE](https://ieeexplore.ieee.org/document/11560928)。可作为传送带定时与 jerk 约束参考；本次未核对全文全部实验参数。

---

**最终推荐版本：** `Event-conditioned Spatial MPD (geometry + tangent + phase) → Frozen epsilon_S → Joint Event-conditioned JD (physical twist + residual + time) → Multi-phase proposals / clean phase refinement → Task-specific Costs + Event Executor + Unified Validator`。

保留 s=1 静止；允许 s_e=1 或内部；先重标注数据而不是立即生成多个任务专用数据集；用同一权重在独立任务中验证能力。如果相位学习没有带来等预算收益，外部采样加后期优化就是有效的最终方案，不必强求联合扩散所有变量。
