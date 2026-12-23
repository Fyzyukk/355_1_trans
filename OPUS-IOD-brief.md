# MI450 OPUS GEMM 的 IOD-aware 优化初步方案

## 要解决的问题

IOD 是 I/O Die。这里的 IOD-aware GEMM 指根据计算位置和显存归属安排 B 权重与任务。按给定 PPT 的 SPX/NPS1 模型，AID0、AID1 各有本地 HBM 域。WG 在 AID0 执行时，访问 home1 的 B 可能产生跨域流量。虚拟地址连续和计算任务归属都不能保证 B 全部在本地。

优化的目标是让执行任务的 AID 与该任务 B 块的 home 一致。主要观察远端读流量和 GEMM 耗时。WMMA 数学运算保持原样。

## 什么场景值得试

- 推理 decode、小批量线性层或权重复用充分的 MoE 专家矩阵。M 小、N/K 大、B 读量占主导，权重可以预先打包并反复使用。
- 先用 profiler 验证瓶颈。跨域访问明显、B 主要来自 HBM 时优先。大 M 计算受限、B 主要命中缓存、权重频繁更新、任务太少导致负载不均时，先估计成本。
- 两个前提要独立核实。设备能否预测 B 地址的 home，当前 launch 能否可靠判断 Cluster 所在 AID。若只有计算正确的证据，暂不下本地性结论。

## 接入现有 kernel 的三个位置

| 位置 | 改动 | 注意事项 |
|---|---|---|
| 权重准备或 B preshuffle | 将每步所需 B 片段整理为对齐的 16 KiB 块，成对放置到目标 home。可先额外 Pack，验证后再融合 | 保留原 consumer 期望的块内布局。原权重和新缓冲分别配套旧、新 reader |
| Cluster 入口 | 在 1×4 方案中，一个任务 u 对应 4 个 N tile。给 AID0 分偶数任务、AID1 分奇数任务。用 nt=4u+r 更新输出列和所有依赖列号的索引 | 奇偶是软件约定。只改任务编号，WG 驻留由硬件决定 |
| B producer 的 K 循环 | 共享 Pack 的地址函数，按 nt、kt 和分块号选择 TDM 源。LDS 目的位置遵守旧 pitch 和 padding | 检查 TDM 发射数、等待和 DATA/FREE 同步。先保留 A 与计算路径 |

PPT 的 home 模型取 PA[14]、[17]、[20]、[23]、[26] 的异或。最低参与位为 14，所以对齐的 16 KiB 内 home 不变。16 KiB 是这里选用的布局粒度，不能当作一次 HBM 访问的下限。按此模型直接用 buffer 偏移代替 PA，需要确认物理连续和 128 MiB 物理基址对齐等前提。

| B 数据类型 | BK=128 时一块 16 KiB 的 N×K | 若希望每步两块，可试的 BN |
|---|---:|---:|
| FP16 | 64×128 | 128 |
| FP8 | 128×128 | 256 |
| FP4 | 256×128 | 512 |

以上为起步示例。实际分块要服从现有 kernel 的计算 tile、发射预算和 LDS 资源。FP8/FP4 的 scale 单独保留原布局和逻辑索引。

## 当前 AITER 目录里先看哪里

本次查阅的 [ROCm/aiter gfx1250 目录](https://github.com/ROCm/aiter/tree/c6b7d6b648025fa4c05ac91f383f5d8e7f014a8d/csrc/opus_gemm/include/gfx1250) 对应 main 快照 c6b7d6b6。

首选 opus_gemm_pipeline_a16w16_clusterlaunch_tdm_splitk_ws_gfx1250.cuh。已有 [Cluster 坐标与输出列计算](https://github.com/ROCm/aiter/blob/c6b7d6b648025fa4c05ac91f383f5d8e7f014a8d/csrc/opus_gemm/include/gfx1250/opus_gemm_pipeline_a16w16_clusterlaunch_tdm_splitk_ws_gfx1250.cuh#L155-L184)、[独立 B producer 和 TDM](https://github.com/ROCm/aiter/blob/c6b7d6b648025fa4c05ac91f383f5d8e7f014a8d/csrc/opus_gemm/include/gfx1250/opus_gemm_pipeline_a16w16_clusterlaunch_tdm_splitk_ws_gfx1250.cuh#L271-L395)。结合 [traits 的 LDS 布局](https://github.com/ROCm/aiter/blob/c6b7d6b648025fa4c05ac91f383f5d8e7f014a8d/csrc/opus_gemm/include/gfx1250/opus_gemm_traits_a16w16_gfx1250.cuh#L284-L296) 核对读写一致性。

该版本 [Python 入口](https://github.com/ROCm/aiter/blob/c6b7d6b648025fa4c05ac91f383f5d8e7f014a8d/aiter/ops/opus/gemm_op_a16w16.py#L368-L376) 和 [C++ 分发](https://github.com/ROCm/aiter/blob/c6b7d6b648025fa4c05ac91f383f5d8e7f014a8d/csrc/opus_gemm/opus_gemm.cu#L318-L341) 对这条路径按 BF16 输入处理。真 FP16 要先找到可用的 FP16 实例或补上对应实例和分发。BF16 只能作为同字节宽度的访存实验。

## 最小实验与判断标准

先固定一个 M tile、batch=1、split_k=1、完整 N/K、1×4 Cluster。主机声明、实例定义和启动配置需要一致。沿用完整网格，暂不增加 Persistent、融合归约或 scale 重排。可从 FP16 的 M=64、N=32768、K=2048、BM/BN/BK=64/128/128 开始，先核实该形状的实例和资源。

1. A 组运行原布局、原读者和原调度，记录正确性、耗时及跨域流量。
2. B 组使用新 Pack 和匹配的 TDM 读者，保留原任务顺序。对齐 LDS 有效数据和输出，分离布局成本。
3. C 组复用 B 组权重，只增加任务重排。对比 B 与 C 看本地性，对比 A 与 C 看最终收益。单独计入权重准备和复用次数。

进入下一阶段的依据是输出正确、实际远端 B 访问降低、目标形状下摊销后时间改善。之后再扩展到 Persistent、多 M、FP8/FP4 和 scale。当前仅为代码分析与实验建议，未改动或实测目标 GPU 内核。
