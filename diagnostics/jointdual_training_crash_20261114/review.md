# JointDual Route B ablation 训练中断与 TensorBoard 检查

检查日期：2026-11-14，时间均为 Asia/Shanghai。

## 结论

最近一次有明确的 Linux 内核内存管理损坏证据；训练数值没有出现 NaN/Inf。
不能凭这些日志确定最终原因是内核、驱动、RAM、CPU/固件稳定性中的哪一项。
第一次中断没有保留下同等级别的内核异常，不能证明两次原因完全相同。

TensorBoard 的快速加载器报错已独立复现：3 个事件文件的零字节尾部触发
`ReadRecordError(BadLengthCrc(...))`。有效前缀仍能读取，因此该报错本身
不代表全部曲线或 checkpoint 已损坏，也没有证据表明 TensorBoard 引发了死机。

已导出 CRC 验证通过的副本到 `tensorboard_clean/`；原始日志、事件文件和
checkpoint 均未改动。恢复副本是本次检查的静态快照，不自动跟随后续训练。

## 两次训练时间线

| 运行 | 开始 | 最后记录 | 最新 checkpoint | 状态 |
|---|---|---|---:|---|
| terminal A / τr-B | 11-13 21:10:44 | 11-14 01:26:35 | 300,000 | 正常完成，约4小时16分 |
| terminal B / τr-T0 | 11-13 21:11:34 | 11-14 01:07:34 | 300,000 | 正常完成，约3小时56分 |
| terminal A / τr-C，第一次 | 11-14 01:26:46 | TB到02:23:55 | 当时60,000 | TB最后60,700；metrics持久化至60,388 |
| terminal B / τr-T1 | 11-14 01:07:48 | TB到02:23:42 | 78,000 | TB最后77,900；metrics持久化至77,808 |
| τr-C，最近一次 | 11-14 13:04:41 | metrics到15:49:09 | 265,000 | 从60k续训；metrics最后265,048；TB最后264,900 |

第一次 A/B 是先完成 B/T0 后自动进入 C/T1，并非同一个网络训练3–4小时就
固定触发异常。最近一次只有 C 的续训记录，未发现 D、T2、T3 或 c 的新训练目录。
T1 没有新增 resume_history，仍停在第一次的78k。

第一次系统 journal 到02:23:29中断，下一次启动12:41:41报告 journal
`corrupted or uncleanly shut down`。最近一次启动于12:41:41，journal最后到
15:48:49，下一次启动于19:37:18。日志与文件落盘时间存在数十秒差异，不能
将某一文件的最后修改时间精确等同于冻结发生时刻。

## 最近一次内核异常

`kernel_latest.txt` 保存了原始调用栈。关键时间：

- **15:42:12**：`BUG: Bad page state in process python`，PID **7611**。
  PID 与最近一次 τr-C 的 TensorBoard 事件文件名一致。
- `page dumped because: corrupted mapping in tail page`。
- 调用栈经过 `free_tail_page_prepare → truncate_inode_pages_range →
  ext4_evict_inode → filename_renameat2 → __x64_sys_rename`。
  与 checkpoint 临时文件原子替换的系统调用路径一致；这只是异常被发现的位置，
  不足以证明 Python 保存代码或数据盘就是根因。
- **15:42:29**：另一个进程 `JITWorker` 出现 `list_del corruption`，随后
  `Oops: general protection fault`，调用栈位于内核页分配器 `__rmqueue_pcplist`。
- 内核被标记 `BAD_PAGE`。Linux 文档对 B 标记的定义是坏页引用或异常页标志：
  <https://www.kernel.org/doc/html/latest/admin-guide/tainted-kernels.html>。

这不是仅一个训练进程的常规 Python exception。检查的两次时间范围内未发现
OOM-kill、NVIDIA Xid、GPU fallen-off 或临界温度告警；缺少记录不能排除所有
供电、温度或驱动问题。

还发现 Realtek 网卡 `04:00.0` 的 NETDEV WATCHDOG，以及13:16:10该设备的
IOMMU DMA write fault；它不是 GPU（GPU在01:00.0），目前不能证明与死机有关。

## 内存与设备状态

`memory_sar.txt`、`swap_sar.txt` 为历史系统采样：

- 第一次02:20，available **56,222,652 KiB，约53.6 GiB**。
- 最近一次15:40，available **59,607,952 KiB，约56.8 GiB**，swap **0**。
- 最近一次13:10至15:40，anon使用大致稳定，available维持约56.8–57.0 GiB。
  free下降主要伴随page cache增长，不支持“训练耗尽64GB内存”的解释。
- 数据盘剩余约2.1TB，系统盘剩余约775GB，未满。
- 在主机环境只读验证，GPU RTX4090D、驱动580.178.04正常响应；检查时38°C、
  显存约1300/24564MiB。该值是空闲时状态，不是异常前历史负载值。
- 数据盘主机挂载为rw。沙箱内GPU设备隐藏、数据盘映射ro，不能把沙箱内
  nvidia-smi失败或ro输出当成主机故障证据。

机器为i9-14900K、Z790 DDR5主板，BIOS1012/2023-11-29，当前微码0x133。
旧BIOS日期不能直接推出当前CPU微码未更新。Intel对13/14代桌面平台的稳定性
说明可作为固件设置排查背景，不构成该机器CPU损坏的诊断：
<https://community.intel.com/t5/Blogs/Tech-Innovation/Client/Intel-Core-13th-and-14th-Gen-Desktop-Instability-Root-Cause/post/1633446>。

## Checkpoint 与日志完整性

4个last.pt均可用torch.load读取，模型、EMA和optimizer状态中的张量均为有限值。
这说明序列化可读；不是对数值正确性、训练质量或硬件稳定性的证明。

尤其τr-C的265k是在15:42内核首次报错后保存，恢复训练时更保守的选择是
**首次内核报错前的260k**：

```text
data_trained_models/jointdual_route_b_ablations/
  terminal_a_20261113_211039/c_tau_r/step-00260000.pt
```

该文件时间15:41:26。若从旧checkpoint继续，需按训练器规则使用新的output-dir，
避免与更高步数的last.pt冲突。T1的last.pt为78k，且早于本次续训。

C的metrics.jsonl有6,583个零字节、train.log有1,493个；T1的对应文件有4,037和361个。
这些是异常中断/未完整落盘的证据，不应简单按每一行都有效的JSON读取。
最新checkpoint保存成功而metrics更早的数据缺失，反映不同文件的落盘顺序不一致；
不能以metrics的最后步数替代checkpoint内部step。

## TensorBoard 恢复与验证

| 事件文件 | 有效字节 | 丢弃的纯零尾部 | 最后有效step |
|---|---:|---:|---:|
| C，第一次 | 405,061 | 443 | 60,700 |
| C，最近一次 | 1,371,436 | 724 | 264,900 |
| T1 | 519,926 | 266 | 77,900 |

9个事件文件全部逐条校验TFRecord长度CRC、数据CRC及Event解码。
其中6个完整，3个仅丢弃上述损坏尾部；所有完整记录原样保留。
C续训中已有的purge/session标记原样保留，恢复曲线不会新增人工数据。

使用训练环境TensorBoard2.13.0进行本地HTTP测试：原日志快速加载器复现CRC
警告，但8个run的train/loss接口仍返回200。恢复副本使用Python加载器也测试
8个run，并验证C到264,900、T1到77,900、其余run到300,000。
详见`http_checks.json`和两个`*_server.log`。测试服务均已关闭。

查看恢复副本：

```bash
cd /home/eric/Projects/MotionPlanningDiffusion/mpd
/home/eric/anaconda3/envs/mpd-splines-public/bin/python -m tensorboard.main \
  --logdir diagnostics/jointdual_training_crash_20261114/tensorboard_clean \
  --load_fast=false --host 127.0.0.1 --port 6006
```

打开`http://127.0.0.1:6006`。如原报错不是BadLengthCrc，需要原始traceback
进一步判断，不能把所有页面错误都归为这个文件尾部问题。

## 后续排查顺序

1. 先处理系统稳定性，再开展长时间正式训练。现有日志不能通过改网络确定解决。
2. 可用已经安装的6.8.0-149内核作短期对照，与本次7.0.0-43比较；这是定位
   内核/驱动回归的实验，不保证切换内核即可修复。不要同时改变多个训练因素。
3. 检查BIOS厂商更新和CPU默认功耗/电压设置；记录当前XMP/超频情况，使用默认
   稳定设置并安排离线内存测试，以区分硬件/固件稳定性问题。
4. 下一轮保留CPU/GPU温度、功耗、内存和kernel journal时间序列，确认第一条
   异常出现在哪一层；本次没有历史GPU温度/功耗记录，不能回溯排除这些因素。

本次未更改BIOS、驱动、内核、挂载、训练配方或原始记录，也没有启动新的训练。
