# OPUS GEMM IOD V7.0 · gfx1250 BF16 WS 试验版

本次基于 [ROCm/aiter main 20829516](https://github.com/ROCm/aiter/tree/20829516a99efdca11434fa924c83a2d20416225/csrc/opus_gemm/include/gfx1250)。在 V6.6 打包接口上增加一个公共头文件，修改一个非 Persistent 的 Cluster Launch Workspace Pipeline。未改动已发布的 kid、CO、自动选型和 reduce Kernel。

**入口需要显式选用新 Traits。** 普通 AITER GEMM 调用仍按原布局读 B。将打包后的 B 交给普通实例会算错。包内的 `checks/ws_smoke.hip` 实例化了原始和两条实验路径，用于单独编译验证。还未在 gfx1250 上编译或运行，不能据此判断真实带宽和跨 AID 流量。

## MI450 单卡快速验证

已有 AITER 源码时，可直接在本目录运行，无需给现有仓库打补丁。推荐 [AITER 20829516](https://github.com/ROCm/aiter/tree/20829516a99efdca11434fa924c83a2d20416225)，需要 Linux、可用的 gfx1250、ROCm PyTorch、pytest 和支持 gfx1250 TDM 的 hipcc（Clang 22 或更新版本）。

```bash
python run_mi450.py /path/to/aiter
```

将 `/path/to/aiter` 换成含 `csrc/` 的 AITER 仓库根目录。脚本优先使用这里的 Pipeline、公共头文件和 Python Pack，从指定的 AITER 源码读取其余头文件。在临时目录编译测试库，不覆盖现有 GEMM。加 `--dry-run` 可只检查头文件与命令。加 `--phase 1` 可切换到其他调度相位，范围为 0 到 7。

默认用例全部通过时，末行包含 `PASS 19 HIP workspace launches`。这项检查比较每个 Split-K 分片和汇总结果。它不验证物理 home、跨 AID 流量或速度。若需要集成到 AITER 仓库，再使用下面的补丁。

## 选择补丁

从 AITER 根目录执行。KIT 指向解压后的 `MI450-OPUS-IOD-V7.0` 目录。两个补丁只选一个。

```bash
# 已将 V6.6 合入本次 main 基线，只需要两个 C++ 文件
PATCH="$KIT/opus-iod-v7.0-ws-only.patch"

# 干净的本次 main 改用下面一行，包含 V6.6 Python 和测试
# PATCH="$KIT/opus-iod-v7.0-main.patch"

git apply --check "$PATCH" && git apply "$PATCH"
```

两个补丁都保留 main 现有的 `moe_shuffle_weight_iod`。若只看 C++，可以单独应用两文件补丁。执行随附的 Python 验证还需要 V6.6 打包接口和两份测试。优先应用补丁，避免直接覆盖其他 main 版本的文件。

## 代码位置

相对于 `csrc/opus_gemm/include/gfx1250/`，只有以下两个 C++ 文件发生变化。

| 文件 | 内容 |
| --- | --- |
| [opus_gemm_iod_gfx1250.cuh](src/csrc/opus_gemm/include/gfx1250/opus_gemm_iod_gfx1250.cuh) | 新增的公共函数。包括 Traits 开关、尺寸约束、按 8 个 Cluster 重排、16 KiB 槽地址、MX Scale 单元基址、BF16 的 LDS 行配对。 |
| [opus_gemm_pipeline_a16w16_clusterlaunch_tdm_splitk_ws_gfx1250.cuh](src/csrc/opus_gemm/include/gfx1250/opus_gemm_pipeline_a16w16_clusterlaunch_tdm_splitk_ws_gfx1250.cuh) | 在现有模板中选择 B 的 TDM 路径。只改调度坐标、B Producer、Consumer 中 B 的 LDS 读法。 |

完整包还包含在本次 main 上合入的 [shuffle.py](src/aiter/ops/shuffle.py)、[gemm_gfx1250_iod.py](src/aiter/ops/opus/gemm_gfx1250_iod.py) 和两个 `op_tests`。Python 打包算法沿用 V6.6。

## 三个可对照的实例

```cpp
using Base = opus_cluster_tdm_splitk_ws_traits_gfx1250<
    128, 64, 128, 128, opus_gfx1250::kCtdmLayoutTileM,
    bf16_t, bf16_t, fp32_t, fp32_t, false, 3, 1, 1, 4>;

using Linear = opus::iod::WithIodB<Base>;
using Remap0 = opus::iod::WithIodB<Base, 0>;
```

| 测试编号 | Traits | B | Cluster 顺序 |
| --- | --- | --- | --- |
| 0 | `Base` | 原始 BF16，连续 [N,K] | 原顺序 |
| 1 | `Linear` | `shuffle_weight(B, mode="iod")` | 原顺序 |
| 2 | `Remap0` | 同一份已打包 B | 每组 8 个 N Cluster 按 phase 0 重排 |

以 `gemm_a16w16_clusterlaunch_tdm_splitk_ws_kernel_gfx1250<Traits>` 实例化。普通 Traits 仍进入上游分支。各实例保持原有 kargs 布局及字段语义，`stride_b=K`，B 是同形状但字节顺序不同的 BF16 张量。没有用指针或 stride 暗传调度参数。

实验实例固定 `BM/BN/BK=64/128/128`、`Cluster=1×4`、128 线程、3 个 LDS 槽、1 WG/CU。M 为正，N 为 1024 倍数，K 为 128 倍数。支持非整 M tile 和不产生空尾段的 Split-K。使用 `opus::iod::valid_ws_shape` 在启动前拒绝无效形状。测试入口还检查指针对齐、网格尺寸和步长上限。普通对照实例仅在每个 split 最多两个 K step 的测试里启动，避免在这个三槽配置上同时发射三次完整的 32 KiB B 传输。

## 一轮 K 的数据流

1. 以 `tile_col / 128` 取得 B 的逻辑 N 单元号。每 512 列为一条目标 home 分组。单个 Cluster 恰好覆盖一组。修改后的逻辑列同时用于 B 与 Workspace 写回。A、WMMA、归约坐标保持原有语义。
2. 每轮取两个 BF16 单元，各为 `128N × 64K × 2 B = 16 KiB`。K 单元编号用 `2 * (k_step_beg + k) + h`，其中 h 为 0 或 1。总单元数为整个逻辑 K 的 `K / 64`。Split-K 采用全局坐标。
3. `b_offset` 返回相对 B 起点的字节偏移。TDM 以两个独立源地址发射。每半把相邻两行拼成一行，形成 64 行，每行 128 个 BF16。LDS 行距为 136 个 BF16，所以第二半从该槽的第 8704 个元素偏移处起写，即 17408 字节，包含 padding。
4. B Producer 发出下一步低半后执行 `s_wait_tensorcnt<1>()` 再通知上一槽，最后一次用 `<0>` 排空。每步只通知一次 DATA，重用槽前等待 FREE_B。实际指令与同步仍需 HIP 编译和实机校验。
5. Consumer 用配对的行布局和 lane 奇偶位恢复每个 BF16 元素的读取位置，WMMA 保持原形状。FP32 Workspace 仍按原逻辑列写回。

任务重排只改变执行顺序。相位固定在编译期，全 launch 一致。phase 0 的前八个任务为 `0,2,4,6,1,3,5,7`。不足八个的最后一组保持原序。每个 M tile 和每个 split 独立使用同一排列。它保证任务覆盖，不自动判断硬件实际 AID。多 M、多个 split、不同队列下需要分别确认调度与实际页面归属。缓冲区连续和指定 `out` 均不保证物理 home。

## CPU 校验

推荐 Python 3.12、PyTorch 2.9、pytest 和 C++17 编译器。命令在已应用补丁的 AITER 根目录执行。测试脚本使用打包测试提供的隔离加载方式，直接读取该目录的实现。

```bash
python -m pytest --noconftest --disable-plugin-autoload -p no:cacheprovider -q -rs \
  op_tests/test_shuffle_iod_gfx1250.py op_tests/test_iod_scale.py
c++ -std=c++17 -O2 -I csrc/opus_gemm/include "$KIT/checks/reader_host.cpp" -o /tmp/opus_iod_reader
python "$KIT/checks/verify_ws.py" --root . --host /tmp/opus_iod_reader
python "$KIT/checks/check_schedule.py" --root .
```

本机通过 112 项 Python 测试，跳过 6 项 gfx1250 测试。C++ 主机验证覆盖全部 16384 个 BF16 LDS 读位置、分组重排、尾部、64 位偏移。另验证 20 组 MX 数据读回、8 组 BF16 分块与 Split-K 矩阵乘法。事件测试提取实际 B Producer 分支，用记录器代替 TDM 和 barrier，检查了 1472 种顺序。记录器只检查请求、索引和通知顺序。

## gfx1250 单卡测试

需要 Linux ROCm 环境，具备 gfx1250 TDM、Cluster Launch 和 named barrier 支持的 HIP 编译器，ROCm Clang 22 或更新版本，以及 ROCm PyTorch。启动样例与验证脚本位于 `checks/`，不会向 AITER 的生产 manifest 注册新 kid。

```bash
hipcc -x hip --offload-arch=gfx1250 -std=c++20 -O3 -fPIC -shared \
  -Werror=ignored-attributes -DOPUS_TEST_PHASE=0 \
  -I csrc/include -I csrc/opus_gemm/include \
  "$KIT/checks/ws_smoke.hip" -o /tmp/libopus_iod_ws.so
python "$KIT/checks/verify_ws.py" --root . --gpu /tmp/libopus_iod_ws.so
```

`OPUS_TEST_PHASE` 在 0 到 7 之间选取。脚本检查每个 FP32 Workspace 分片，并在 CPU 汇总对照原始矩阵乘法。它不调用生产路径的 reduce、bias、自动选型或计时。测试通过后还需确认物理页面、Cluster 到 AID 的实测对应关系，比较原顺序和重排后的远端流量与耗时。

本版只接通 BF16 纯 IOD。MXFP8 / MXFP4 的 Scale 单元偏移辅助函数只计算基址，未在 GPU GEMM 里增加 Scale Reader。FP16、Persistent 和其他 Pipeline 不在这次改动范围。
