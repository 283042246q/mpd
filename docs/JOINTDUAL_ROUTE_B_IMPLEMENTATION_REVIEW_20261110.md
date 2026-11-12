# 路线 B 实现复核：冻结空间先验与联合时空残差

日期：2026-11-10。本文是静态代码审查、文献调研和实现设计；没有执行训练、推理、模型 forward 或实验验证。承接 [前两步方案](JOINTDUAL_SPATIAL_PRESERVATION_AND_WORLD_SAMPLING_PLAN_20261110.md)，以下细节对其路线 B 作修正与收敛。

## 1. 斟酌后的结论

**路线 B 值得尝试，但第一版应定位为“冻结旧 MPD 空间先验，学习联合时空分布相对它的残差”，而不是“冻结现有 JD 的空间头”，也不是“复制整个 ControlNet”。**

建议第一版：

1. 直接包装已有 MPD 空间模型及其 context encoder，全部冻结；不立即训练新的空间学生。
2. 保留旧模型的空间坐标、alpha 表和 task 编码；新增分支使用相同空间噪声状态。
3. 新增小型联合修正模块，输出空间 epsilon 残差和时间 epsilon；先用输出残差，不修改旧 U-Net 的内部计算。
4. 完整 P/z 标签上的残差在 KNOWN、EMPTY 和训练时 NULL 条件下均可学习。只有空间单独调用才 bypass 联合分支。
5. 先短暂训练 timing/world 路径，再开放空间残差，始终先保持旧骨干冻结；最后是否解冻由独立消融决定。
6. 初版只做一种 timing 表示，建议从 c 开始，减少 Tmax/Tmin 耦合的调试维度；这不代表 c 已被证明优于 tau_r。

关键修正：**保留基础网络的函数，不等于要求完整联合模型保持基础空间边缘分布，更不等于保证完整系统仍有 Phase5 的成功率。** 如果只允许极小残差，可能保住了旧输出却限制了动态绕行；如果残差过强，也可能重新覆盖旧先验。这个权衡需要被明确测量。

## 2. 调研如何改变了设计

| 文献 | 与本方案直接有关的事实 | 实现取舍 |
|---|---|---|
| [ControlNet，2023](https://arxiv.org/abs/2302.05543) | 冻结原扩散骨干，用可训练分支和零初始化连接增加条件 | 借鉴初始恒等行为；不照搬大规模 encoder 副本 |
| [T2I-Adapter，2023](https://arxiv.org/abs/2302.08453) | 轻量适配器可在冻结骨干上接入控制信号 | 优先小分支，但其图像结果不能证明小模块足够解决轨迹拓扑改变 |
| [UniDiffuser，ICML 2023](https://arxiv.org/abs/2303.06555) | 联合、条件、边缘扩散与各模态的噪声水平有关 | P/z 不是“空间模型外接一个独立时间头”即可得到正确联合模型 |
| [Diffusion Forcing，2024](https://arxiv.org/abs/2407.01392) | 通过训练覆盖独立噪声水平支持不同采样方式 | 不在只见同一 k 的模型上随意异步去噪 |
| [Learning without Forgetting](https://arxiv.org/abs/1606.09282) | 旧输出监督可以约束适配中的遗忘 | 冻结骨干时不必为恒定函数做无效蒸馏；仅在解冻或训练学生时启用 |
| [JM2D，CoRL 2025](https://arxiv.org/abs/2509.08775) | 生成模块与优化模块的直接组合可能有兼容问题 | 必须把 sampler/guide 差异和模型差异分开；冻结旧先验不自动继承旧规划器性能 |

ControlNet 的图像实验不支持“本项目也会更快/更省显存”的数值承诺。本文有关联合 score、梯度路径和 EMPTY 路由的判断，是根据概率分解和仓库代码作出的设计分析。

## 3. 首先修正 EMPTY 硬关闭残差的问题

上一版建议 EMPTY 时 r=0，目的是保住空间先验。对**独立空间生成模式**可以这样做；对**同步 P/z 联合扩散**则约束过强。

即使 W=EMPTY，轨迹的曲率、长度、关节速度/加速度限制也会影响 timing。因此通常有：

\[
p_k(P_k,z_k\mid a,\mathrm{EMPTY})\ne
p_k(P_k\mid a,\mathrm{EMPTY})p_k(z_k\mid a,\mathrm{EMPTY}).
\]

联合空间 score 可写为：

\[
\nabla_{P_k}\log p_k(P_k,z_k\mid a,W)
=\nabla_{P_k}\log p_k(P_k\mid a,W)
+\nabla_{P_k}\log p_k(z_k\mid P_k,a,W).
\]

旧空间模型最多提供一个空间先验的近似，第二项即使 EMPTY 也不必为零；旧训练数据与当前联合数据的空间边缘也可能不同。所以残差实际上包含：动态 world 修正、时空统计耦合、训练边缘分布差异，而不是仅包含“避障位移”。

**修订路由：**

| 输入模式 | 空间输出 | 时间输出 | 用途 |
|---|---|---|---|
| spatial-only | 原 B | 无 | 静态保留诊断、独立空间调用 |
| joint / EMPTY | B + R | T | 完整无动态障碍联合标签 |
| joint / KNOWN | B + R | T | 动态联合规划 |
| joint / condition-dropout NULL | B + R | T | 已有完整标签，仅隐藏 world 条件 |
| 没有 timing 标签 | 不进入联合分支 | 不构造伪输出 | 不把缺标签当 EMPTY 或 NULL 联合监督 |

`world_state=EMPTY` 是合法语义，不是关闭开关。若希望 EMPTY 严格采用旧空间分布，应另设“先采空间，再条件采 timing”的 factorized 模式，并承认它改变了生成过程。

我们保留两种不同的保证：**B 在相同输入下保持原输出**是可逐位/容差验证的工程性质；**B+R 的完整规划质量**是实验问题，不能由冻结推出。

## 4. 代码核对：哪些东西可以直接复用

### 4.1 空间骨干的选择

优先使用当前 Phase4/Phase5 共享的旧 MPD EMA 空间 checkpoint。读取对应 Warehouse `args.yaml` 可见 `predict_epsilon=true`、100 diffusion steps、cosine schedule、degree=5、`context_qs=true`、default conditioning。这些是文本配置事实；本次未加载二进制 checkpoint 核验 buffer。

不选择“现有 z010 的空间半边”：其空间 encoder/decoder 接收 hz 和 fusion，删除 z/world 输入或冻结一个 head 都无法保持原函数。把 JD 复制成一个固定 teacher 可以做保留对照，但不能叫恢复旧 MPD 空间先验。

[旧模型](../mpd/models/diffusion_models/diffusion_model_base.py)、[TemporalUnet](../mpd/models/diffusion_models/models.py)、[context 编码](../mpd/models/diffusion_models/context_models.py) 提供可复用模块；[factorized runtime](../scripts/runtime/factorized_runtime_engine.py) 已证明仓库存在包装原空间模型的接口路径，但其 sampler 不等于本方案 sampler。

### 4.2 不能直接复用 `predict_x_recon` 作为 raw epsilon

`predict_x_recon` 会计算 context、调用 denoiser、转换 clean prediction 并 clamp 到 [-1,1]。训练残差时需要的是 **clamp 前 raw prediction**。若先 clamp 再逆推 epsilon，边界处的监督和梯度语义已经改变。

建议增加独立 wrapper，而不改旧模型的默认行为：

```text
FrozenSpatialPrior.encode_task(raw_request) -> legacy_context_embedding
FrozenSpatialPrior.predict_raw(x_k, k, cached_context) -> raw_prediction
FrozenSpatialPrior.as_epsilon(raw_prediction, x_k, k) -> epsilon_B
FrozenSpatialPrior.contract -> schedule / normalization / parameterization / spline
```

旧模型为 epsilon prediction 时直接使用 raw output；若换了 x0 checkpoint，则显式使用 `(x_k - sqrt(alpha_k)*x0_hat)/sqrt(1-alpha_k)`。注意旧代码的 `predict_noise_from_start` 会根据 `predict_epsilon` 分支处理，它不是可无条件调用的通用 x0→epsilon 转换器。

### 4.3 normalization 与 context 是主要兼容风险

旧数据路径通过 `DatasetNormalizer/SafeLimitsNormalizer` 维护多个字段的映射，EE orientation 的 normalized 字段最终被设回原旋转矩阵；旧 EE encoder 按 orientation、position 拼接。JD 则使用 task19，并对 EE 平移和旋转矩阵元素使用其 snapshot 统计。不能把 JD 的 task19 原样送进旧 context_model。

初版固定为两条合法编码路径：原始请求 → 旧 context wrapper → B；同一原始请求 → 新分支 task encoder → R/T。两者可用不同输入编码，但每一条必须在训练/推理完全一致，原始 FK/EE frame 必须相同。

空间 noisy state 只有一个：**使用 B 的空间 normalization**。把已有 JD 标签先反归一化为物理自由控制点，再映射到 B 的空间坐标，然后重新加噪；不能对已加噪 JD 坐标作简单 affine 变换后假装噪声仍是单位高斯。

旧 `LimitsNormalizer.unnormalize` 在越界时存在 clamp 行为；它不适合被当作 arbitrary noisy state 的物理解码器。新的 codec 应显式记录 affine 参数，在 clean prediction 上按明确策略裁剪，训练标签转换不能静默裁剪。统计新标签落在旧有效范围外的比例；若很大，保留旧范围与支持新任务存在真实冲突，需训练空间学生/新先验，而不是悄悄改旧 normalization。

这也意味着不能盲目调用 JD `full_path` 的 q_mean/q_std：要提供与旧 B 坐标匹配的 clean-space adapter，再复用 canonical timing 数学。

## 5. 收敛后的第一版结构

### 5.1 一个冻结骨干，一个小型联合分支

令 x 是 B 坐标下的空间变量，z 是固定训练统计标准化后的六维 timing：

\[
\epsilon_B=B_{\theta_0}(x_k,k,a),\quad
(h,\hat\epsilon_z)=J_\phi(x_k,z_k,k,a,W,\operatorname{sg}(\epsilon_B)),
\]
\[
\Delta\epsilon_P=Z_\omega(h),\qquad
\hat\epsilon_P=\epsilon_B+\Delta\epsilon_P.
\]

这里 Z 是零初始化线性输出投影，J 是可训练联合分支。其 timing head 可以独立命名，便于参数组管理，但 J 的共享部分仍同时受 P/Z 损失影响。冻结 B 解决的是旧空间骨干被更新的问题，不会自动消除新分支内部的多任务竞争。

第一版不抽取旧 U-Net 内部特征，先只使用 x_k、raw epsilon_B 和任务输入。这样不依赖 `MyDataParallel` 的 hook、skip 层名称和共享模块状态，也能避免重复执行旧 encoder。确有瓶颈后再增加显式 `return_features` 接口，不能把训练 hook 当生产数据接口。

```mermaid
flowchart LR
    TASK["原始 q_start 与 EE goal"] --> LC["旧 context wrapper<br/>冻结，可请求内缓存"]
    X["x_k: B 坐标下的 noisy P"] --> B["旧 MPD B<br/>EMA 权重固定 / eval / no_grad"]
    K["同一 k 与实际 alpha 表"] --> B
    LC --> B
    B --> EB["raw epsilon_B"]
    EB --> SG["detach"]
    TASK --> NC["新 task encoder"]
    W["KNOWN / EMPTY / NULL world"] --> E["World Encoder"]
    X --> J["小型联合分支 J<br/>16 个空间 token"]
    Z["noisy z_k"] --> J
    K --> J
    NC --> J
    E --> J
    SG --> J
    J --> HZ["timing head<br/>epsilon_z"]
    J --> ZERO["零初始化空间输出层<br/>Delta epsilon_P"]
    ZERO --> ADD["epsilon_B + Delta epsilon_P"]
    EB --> ADD
    ADD --> DEC["clean 解码后统一物理 guidance"]
    HZ --> DEC
```

### 5.2 可实现的尺寸提案

- 16 个空间 token；每个输入 `[x_k(i), epsilon_B(i)]` 为 14 维，经 Linear 投影到 width=128。
- 使用与 spline 自由变量位置对应的 phase positional encoding；最后一个变量代表末端重复控制点，不能把 16 个点当作均匀执行时间点。
- z6 → MLP128；task19（新分支自己定义规范）→ MLP128；扩散 k 或由实际 alpha 计算的 logSNR → embedding128。
- 先用 2–3 个 residual temporal/attention block。保留 16 个位置，不必再压缩到两个瓶颈 token；中间一处 world cross-attention，4 heads。
- timing head 从空间 token 汇聚表示与 z embedding 预测 6 维；空间 head 为逐 token 的 128→7 零初始化投影。
- WorldEncoder 可复用现有 13 维 feature 语义和 KNOWN/EMPTY/NULL state。权重是否迁移需校验版本、物理单位和时间编码，不能只按 shape 决定。

这是候选配置，不宣称已知参数量或耗时。机械臂位置在关节空间、world 在笛卡尔空间，简单 attention 不保证学会 FK 关系；如果碰撞关系难学，再加入从当前 clean estimate 计算的 FK/相对几何特征，并同步增加训练与推理成本审计。首版不混入这个新变量。

### 5.3 输出残差与特征注入的取舍

| 方案 | 优点 | 风险 | 本轮选择 |
|---|---|---|---|
| epsilon 输出残差 | 接口小；B 全程 no_grad；初始可对齐；易测残差规模 | 小分支可能缺乏复杂空间模式修正能力 | 首选 |
| decoder/skip 特征注入 | 使用旧层级特征，可能更有效利用空间结构 | 需要改 forward；梯度要穿过冻结 decoder，显存并非免费 | 后续消融 |
| 复制大部分 encoder，ControlNet 式 | 初始化与特征表达更接近原骨干 | 参数/算力增加，容易掩盖结构收益 | 暂不做 |
| 直接微调原 B | 表达自由度高 | 不再具有旧函数保留性质 | 只有冻结版本证实容量不足才考虑 |

**冻结参数不等于可以到处 `no_grad`。** 输出残差方案中 B 在相加之前独立运行，可以 no_grad；若 adapter 注入冻结 decoder 中间，decoder 虽不更新参数，仍须保留对输入激活的 Jacobian，不能用 no_grad 把 adapter 的梯度切断。[ControlNet 方法说明](https://arxiv.org/html/2302.05543v3) 提供了此类连接结构的背景。

## 6. schedule、timing 与同步采样契约

### 6.1 alpha 表比“都是 100 步 cosine”更重要

第一版读取 B 的实际 `alphas_cumprod`，用同一张表对 x/z 加噪并训练 J。表的 dtype、边界和 hash 写入 checkpoint。相同 schedule 名称不代表实现和数值完全一致。新增 timing 网络因此从该 schedule 下训练，不能直接沿用另一个 timing 模型的表。

每个样本一个 k，空间和时间噪声独立采样：

\[
x_k=\sqrt{\bar\alpha_k}x_0+\sqrt{1-\bar\alpha_k}\epsilon_P,
\quad z_k=\sqrt{\bar\alpha_k}z_0+\sqrt{1-\bar\alpha_k}\epsilon_Z.
\]

之后每个 joint step 只调用 B 一次、J 一次，二者根据同一个旧状态计算输出，再同时更新 x/z。不要先更新 P，再将新 P 输入 T，当成同一个同步联合 step；那改变了训练时状态分布。

### 6.2 canonical codec 与 legacy 坐标分离

建议新接口分为两层：

```text
SpatialStateAdapter: x_clean -> physical P_free -> full P21
CanonicalTimingCodec: physical P21 + z -> q(s), t(s), dq, ddq, duration
```

自由控制点布局、degree、knots、rest-to-rest 扩展必须逐项一致。x 的 normalization 与 z 的 normalization 独立保存。q_start 固定在物理完整路径中，末端 pose 仍是软目标，不能用 teacher q_goal 替换请求。

canonical 时间积分沿用一套固定网格/插值，不因网络 cost_points 改变总时长。c、tau_r 单独训练和版本化；初版 c 会有 duration 越界风险，不能靠无记录地 clamp T 来隐藏。越界候选的 deadline 恢复、动态查询有效域和最终拒绝标准全部记录。

### 6.3 residual 的尺度与 clamp 顺序

对 epsilon 残差，有：

\[
\Delta x_0=-\sqrt{(1-\bar\alpha_k)/\bar\alpha_k}\,\Delta\epsilon_P.
\]

因此同样大小的 epsilon 修正在高噪声区间可能造成更大的 clean 变化。不能只看 `||Delta epsilon||`，要同时按 k 记录 clean 位移、clamp 比例、目标误差和有效时长比例。

初版保持 raw epsilon 联合 MSE，先合并 B+R，再解码 clean，随后按坐标契约 clamp/固定边界。不要先 clamp B 的 clean 估计再添加一个按 raw epsilon 训练的修正，也不要把 noisy x_k 限制到 [-1,1]。

不要一开始加入“残差只在最后 30% 噪声步打开”的硬规则：高噪声阶段可能决定路径模式。如果要增加 g(k) 或 residual clipping，必须作为显式模型/采样变体，并确认训练覆盖，而不是为保住旧模型随意关掉联合能力。

## 7. 训练顺序：保持短预热，主训练仍要联合

### 7.1 推荐阶段

| 阶段 | B / 旧 context | J 共享部分、world、timing head | 空间残差 head Z | 目的 |
|---|---|---|---|---|
| 0：契约校验 | 固定 | 尚不训练 | 零初始化 | 先确认基础输出与坐标转换，而不是先长训 |
| 1：timing 短预热 | 冻结 | 训练，只用 LZ | 固定为零 | 建立基本时序/world 表征；不作为完整 joint 结果 |
| 2：联合适配 | 冻结 | 训练 LP + LZ | 开放训练 | 学习联合空间修正；EMPTY/KNOWN/NULL 均覆盖 |
| 3：可选短联合收敛 | 仍优先冻结 | 较小 LR，按验证选点 | 训练 | 优先改善 adapter，不默认解冻旧 B |
| 4：研究性部分解冻 | 单独副本解冻指定 decoder 参数 | 训练 | 训练 | 只有冻结版本容量不足时做独立消融 |

阶段 1 不是“先把时间训到最优”。时间通常更早出现验证退化，长时间单训 timing 可能正好重现问题。可先给 1k–3k 更新的预算上限作为试验起点；观察分桶 Z loss、duration 有效率后进入联合阶段。阶段 2 以短窗口迭代评估，不先承诺 200k 步。

### 7.2 数据使用必须有实际梯度意义

S 只有空间标签，E/D 有完整 P/z。B 冻结且 S 路由只调用 B 时，S 不更新任何参数；不应占据训练 batch 冒充 replay。阶段 1/2 主要训练 E/D，S 用于独立空间诊断。E/D 的空间标签本身也在 LP 中监督新分支。

如果希望 S 对联合模型有实际帮助，有两条合法路径：

- 对 S 做真实 retiming 和完整验证，得到 E；但由单一 retimer 形成的标签偏好应记录。
- 进入空间学生/部分解冻方案后，用 S 的空间监督和固定 teacher 保留损失。

不能给 S 随机 z，再要求联合空间输出对所有 z 都等于旧 B。这会把前述必要的时空条件关联主动压掉。

### 7.3 残差训练目标与正则

\[
L_P=\mathrm{MSE}(\epsilon_B+\Delta\epsilon_P,\epsilon_P),\quad
L_Z=\mathrm{MSE}(\hat\epsilon_Z,\epsilon_Z).
\]

等价地，可以把空间监督写为 residual target `epsilon_P - stopgrad(epsilon_B)`。不要把目标设为“动态轨迹减参考路径”：后者是 clean 几何差，不是当前 epsilon 残差，两条随机路径也未必有合理一一对应。

初版以 LP+λZ LZ 为主，记录未加权 loss。保留能力来自 B 固定，不需要对 B 再做蒸馏。残差 L2 若加入，必须弱且单独消融：强惩罚等价于让联合模型坚持旧边缘分布，可能惩罚正确的绕行。

空间残差 head 零初始化时，第一步来自 LP 的梯度可以更新该 head，但其上游 LP 梯度为零；下一步 head 非零后才能向上游传播。共享 J 还可收到 LZ 梯度，因此不能以“第一步某些空间梯度为零”判定网络坏了。不要把 head、其输入和额外乘性 gate 同时全部置零。

### 7.4 时间再度过拟合时怎么办

先看验证 Z、分桶误差、duration/动力学指标，再回滚或早停。减小 time head LR、对时间输出做 dropout 可以试，但共享 J/world 仍在更新，冻结 time head 不会固定时间函数。

若后续确需严格独立控制，可拆分 J 的空间和时间高层，甚至复制 world encoder；这是有参数与泛化代价的新消融，不在第一版同时引入。PCGrad/GradNorm 也应放在记录共享梯度后，不默认所有失衡都需要梯度手术。

### 7.5 函数冻结与 optimizer/EMA

- B 及旧 context 不进 optimizer，`requires_grad=False`，常驻 eval；wrapper 的 `train()` 不能把 B 又切回 train。
- 若输出残差方案不需要 B 的输入梯度，用 no_grad 计算 B。输入物理 guidance 的梯度属于 clean P/z→codec→cost 图，与 denoiser 参数训练图分开。
- 对新增 J/world/head 单独维护 EMA；B 保存引用、hash 和不可变 normalization，不需要每步做相同的 EMA 运算。
- 每次解冻或换阶段记录 optimizer 参数组与状态迁移，不把新参数套上无关的旧动量；不同架构不是原 JD resume。
- 骨干冻结时旧 context 编码可在请求内缓存；world 编码可在每次推理请求内缓存。训练阶段 world encoder 在更新，不能跨 optimizer step 缓存其激活。

## 8. 训练与推理的伪代码接口

下面只是设计伪代码，未运行；需要新 loader/codec/wrapper，不可直接复制到当前 trainer 执行。

```python
# Joint training batch: every row has valid P and z.
x0 = space_contract.normalize_physical(batch.P_free)
z0 = timing_contract.normalize(batch.timing)
k = sample_timestep_from_base_schedule(batch_size)
xk, ep = add_noise(x0, k, alpha_table)
zk, ez = add_noise(z0, k, alpha_table)

with no_grad():
    ctx = frozen_base.encode_task(batch.raw_task)
    eps_base = frozen_base.predict_epsilon_raw(xk, k, ctx)

# Missing-world dropout changes world conditioning, not label validity.
delta_ep, pred_ez = joint_branch(
    xk, zk, k, batch.raw_task, dropped_world, eps_base.detach()
)
pred_ep = eps_base + delta_ep
loss_p = mse(pred_ep, ep)
loss_z = mse(pred_ez, ez)
loss = loss_p + lambda_z * loss_z
# During timing warmup: residual head remains zero; optimize only loss_z.
```

```python
# Synchronous inference at one diffusion step.
eps_base = base.predict_epsilon_raw(xk, k, cached_legacy_context)
delta_ep, eps_z = joint_branch(xk, zk, k, raw_task, world, eps_base)
p0 = clean_from_epsilon(xk, eps_base + delta_ep, alpha[k])
z0 = clean_from_epsilon(zk, eps_z, alpha[k])
p0 = project_clean_space_and_boundaries(p0)
if guidance_active(k):
    p0, z0 = physical_guide.refine(p0, z0)  # denoisers detached
x_next = ddim_update(xk, p0, alpha[k], alpha[next_k])
z_next = ddim_update(zk, z0, alpha[k], alpha[next_k])
```

现有 [factorized sampler](../mpd/inference/factorized_sampler.py) 的 `ddim_update` 从 noisy state 与修正后的 clean 重算 epsilon；旧 DDIM 的部分 clean-x0 路径保留原 noise direction。两者不是同一算法。初版可复用前者以保持 JD 风格，但必须写入协议，不能声称残差为零就复现 Phase5。

建议为 P 和 z 分别设置随机 generator，保证增加 z 的随机数消耗不改变基线 P 噪声，方便做同种子空间对照。实际仍需比较同一初始 x、同一 step 网格、同一 eta/noise、同一 projection 和 guide。

## 9. 推理预算与失败保护不能被架构替代

用户给出的 Phase5 是完整规划器成绩。即便成功加载旧 B，改用 clean joint guide 后也可能重现 F 系列在 ToDrawer 的困难。因此安排两条不同对照：

1. **完整原 Phase5 原样基线**：衡量实际系统收益，不改变其 sampler。
2. **同一新 sampler、同一 physical guide 下 R=0 与 R≠0**：帮助归因新联合分支。R=0 是消融，不一定是正确联合分布。

同批候选、统一验证、相同预算或墙钟预算比较；对空世界做 joint 与 spatial-only 的分开评估，不要求逐样本轨迹相同。

当模型输出越界时，不能自动给失败候选使用 RRT teacher 或只对 JD 增加无限优化。若加入 Phase5 fallback，作为单独混合系统报告调用比例、总耗时和成功率；不能把 fallback 的成功都归为 JD 网络。

## 10. 实现模块、检查项与停止条件

### 10.1 建议新增模块，不侵入旧默认入口

| 模块 | 责任 |
|---|---|
| `frozen_spatial_prior` | 旧 EMA 模型/context 的纯 forward wrapper；契约导出；raw prediction |
| `residual_joint_denoiser` | 16-token 联合小分支、world states、epsilon residual、timing head |
| `residual_joint_dataset` | 物理 P→旧空间坐标；z normalization；E/D 与 S 分流 |
| `residual_joint_trainer` | 阶段参数组、masked supervision、EMA、checkpoint provenance |
| `residual_joint_sampler` | 同步更新、独立随机流、显式 projection/guide 策略 |
| `spatial_state_adapter` | clean x→物理 P21；保持 canonical timing 不被 query resolution 改变 |

这是建议文件职责，不表示这些文件已经创建。已有 `jointdual.py` 的 checkpoint 加载应保持原行为；新结构用独立 architecture/schema 标识。

### 10.2 必须先通过的契约检查（未来执行）

- wrapper raw 输出等于原模型 raw 输出；残差零初始化后 joint 空间输出等于 B，对 KNOWN/EMPTY/NULL 都成立。
- base 参数、buffers、normalizer 在一次新分支优化前后保持不变；检查 `train()` 不改变其状态。
- 物理 P→新状态→P21 的值与导数相符，末端重复点和起点边界正确；新标签越旧范围不能静默裁剪。
- 同一 raw task 在 wrapper 与原 runtime 得到相同旧 context；姿态顺序、EE frame、单位一致。
- alpha 数组及采样 step 列表一致；raw epsilon/x0 转换与 clamp 顺序正确。
- 第一、二次更新的残差 head/上游梯度符合零初始化预期；S 缺 z 时不进入 joint forward。
- EMPTY 不会产生 all-masked attention；NULL 不等于 EMPTY；padding 不影响输出。
- 同一 clean P/z 在不同 cost/output 网格下 duration 一致，时间越界不被隐式外推。
- 同初始 P 噪声下，关闭 adapter 且使用相同 sampler 时，包装层不额外改变 P；这不是 Phase5 全系统等价测试。

这些检查应在获准实现后作为单元/小样本验证完成，本次没有运行。

### 10.3 先后顺序与停止条件

```mermaid
flowchart TD
    A["包装原空间模型与固定契约"] --> B{"输出、坐标和 schedule 一致？"}
    B -->|否| FIX["修接口，不开始训练"]
    FIX --> A
    B -->|是| C["零初始化输出残差<br/>检查冻结与梯度"]
    C --> D["短 timing 预热"]
    D --> E["冻结 B 的联合适配"]
    E --> F{"静态保留与动态指标可接受？"}
    F -->|是| G["固定设置后测试迁移"]
    F -->|否| H["分辨数据偏移、guide、残差容量与时间退化"]
    H --> I["单独选择一个后续消融<br/>特征注入或部分解冻或补数据"]
```

若 normalization 范围/空间标签契约无法兼容，暂停“直接复用旧 B”，先解决空间学生或标签转换；如果残差训练仍有巨大空间误差但训练集也拟合不了，考虑容量；如果训练 loss 很低而新场景失败，优先数据/条件与推理诊断，不继续扩宽。

## 11. 对上一版方案的明确修订

- 将“EMPTY 强制关闭空间残差”改为“仅 spatial-only 调用关闭；joint EMPTY 也学习耦合”。
- 将“静态 replay 在冻结阶段持续训练”改为“没有可训练空间路径时仅监控，或合法 retime 后升级为 E”。
- 将“B 特征直接喂 adapter”收敛为“第一版先用 raw epsilon_B 与 noisy P；内部特征作为后续消融”。
- 不把静态 teacher 的 epsilon 当另一坐标下可直接相加的量；优先沿用旧 B 空间坐标与实际 alpha 表。
- 明确区分旧参数被冻结、旧函数可独立调用、完整联合分布保持、Phase5 系统性能保持四件事；本方案直接保证的只有前两项。
- 暂不在第一轮解冻 B、切换异步 schedule、同时研究 c/tau_r 或增加静态 context。这样失败原因才有机会被分辨。

**最终推荐：以旧空间模型为固定参考，先做一个有明确坐标和噪声契约的小型联合输出残差版本。它的价值是让“是否需要改空间先验”成为可控制的实验变量，而不是预先保证空间先验永远正确或迁移问题必然解决。**
