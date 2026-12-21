# MI355X 实验：FP8 GEMM 的输入会影响功耗和频率吗？

先在同一张 **MI355X（gfx950 / CDNA4）** 上，用同一个 MFMA kernel 只换输入值，测稳态频率、耗时和能量。再用**相同的真实输入**比较原版与候选实现，最后测服务端到端（E2E）。常量比随机快，不能算优化收益。

这是实验步骤，不是 GPU 实测报告。先跑通第 1 节，再按第 2、3 节改本地 host 循环。

> **第一次试跑**：用 8192³，A = CC（两边常量），B = RR（两边随机）。按 `AA → AB → BA` 跑 6 个窗口，每窗约 30 秒预热 + 30 秒计时，合计约 6 分钟，不含编译、初始化和正确性检查。这一轮只验流程，不下结论。

## 1. 选卡，跑通一个有参考结果的 GEMM

先做只读检查。下文 AMD SMI 命令以[文档示例](https://rocm.docs.amd.com/projects/amdsmi/en/docs-10.2.0/how-to/amdsmi-cli-tool.html)为准，逐项核对本机 `--help`，不要照搬不支持的参数。

```bash
rocminfo | grep -E 'Marketing Name:|Name:.*gfx|Uuid:'
hipcc --version
amd-smi --help
amd-smi list --help
amd-smi static --help
amd-smi process --help
amd-smi monitor --help
amd-smi metric --help
amd-smi list -e
```

从同一设备条目核对 **MI355X + gfx950**。将 `BDF` 设为目标 PCI 地址，`HIP_ID` 设为当前环境对应的 HIP 序号；**不是** AMD SMI 的 GPU 序号。容器、分区或可见性掩码会改编号。已有调度器掩码时原样保留，即使为空；没有可用设备就停。用进程内 `hipDeviceGetPCIBusId` 和 UUID/分区 ID 再核对可见设备 0，映射不清就停。

```bash
amd-smi static -g "${BDF:?}" --asic --driver --partition
amd-smi process -g "$BDF"
if [[ ! -v HIP_VISIBLE_DEVICES && ! -v ROCR_VISIBLE_DEVICES && ! -v CUDA_VISIBLE_DEVICES ]]; then
    export HIP_VISIBLE_DEVICES="${HIP_ID:?}"
fi
```

选仓库的 [B 预排 FP8 block-scale GEMM](./block_scale_gemm_bpreshuffle/README.md)，有[多形状校验记录](./block_scale_gemm_bpreshuffle/HANDOFF.md)。从仓库根目录开始，用审过的源码、匹配的 ROCm/OpenMP 和 aiter 头文件（`OPUS_INCLUDE_DIR` 指向包含 `opus/` 的目录）在本机构建：

```bash
cd block_scale_gemm_bpreshuffle
make -B ARCH=gfx950 HIPCC="$(command -v hipcc)" OPUS_INCLUDE_DIR="${OPUS_INCLUDE_DIR:?}"
exe=./build/gemm_a8w8_blockscale_bpreshuffle.exe
"$exe" -b 1 -m 1024 -n 1024 -k 1024 -v 1
# 上一条明确打印 ALL BATCHES VALID 后，再跑目标形状；大矩阵 CPU 全检较慢
"$exe" -b 1 -m 8192 -n 8192 -k 8192 -v 1
```

**形状限制**：这里只用 `block_scale_gemm_bpreshuffle` 的 1024³ 和 8192³，不外推。M、N 要按 256 对齐，K 至少 256 且为 256 的倍数，保证 128 宽的 K 块数为偶数。不要换成 `2437ecd8` 的 [mxfp8_gemm](./mxfp8_gemm/gemm_a8w8_mxfp8_kernel_template.hpp#L374-L415)：它只展开 2×128，不能用于长 K。

**校验失败也可能返回 0**，必须检查输出。原比较只看绝对差，会漏掉 NaN；正式验证在独立的非 fast-math 参考程序显式检查输入、参考和输出的 `isfinite`。[原 host](./block_scale_gemm_bpreshuffle/gemm_a8w8_blockscale_bpreshuffle_host.cc) 随机生成输入和 scale，预热 200 次、计时 100 次；没有模式、种子或长窗口开关。**这两条命令只验通路，不能据此判断降频。**

## 2. 固定执行路径，预生成四组输入

- **设备**：独占同卡同分区，记驱动、ROCm、固件、计算/内存分区、功率上限、频率上限、散热和邻卡负载。保持原有 DVFS 策略，不锁频、不调功率。
- **内核**：独立做一次 dispatch 核对，记录实际符号、kid（无编号则记模板实例）、加载的 code object（CO）SHA-256、grid/block、stream 和启动次数。反汇编确认热循环为 FP8 `v_mfma_*`，不是 WMMA 或回退路径。计时关闭 profiler、trace 和计数器采集。
- **契约**：batch=1，M=N=K=8192，`C=A·Bᵀ`，A[M,K]、B[N,K] 为行主序 E4M3，C[M,N] 为 FP32 覆写。沿用 [traits](./block_scale_gemm_bpreshuffle/gemm_a8w8_blockscale_bpreshuffle_common.h) 的 256×256×128 tile。每次先填逻辑 B，再用 `shuffle_b` 得 `B′[g,n,i]=B[n,128g+i]`；A、B′、C 行步长分别为 K、128、N 个元素。[主循环](./block_scale_gemm_bpreshuffle/gemm_a8w8_blockscale_bpreshuffle_kernel_template.hpp) 每次处理两块并单独收尾，8192 对应 64 块。FP32 `SFA[K/128,M]`、`SFB[N/128,K/128]` 首轮都设 1；不改 scale 路径。

只改本地 host，编译一次，四组共用同一可执行文件。把 `main` 里四次 `rand_vector` 换成以下初始化（补 `#include <algorithm>`）。C 为非零常量，R 为固定种子 `U[-1,1]` 转 E4M3，检查有限、无饱和。

```cpp
std::fill_n(host_sfa.get(), sfa_count, 1.0f);
std::fill_n(host_sfb.get(), sfb_count, 1.0f);
auto fill = [](host_fp8_t* x, size_t n, char mode, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (size_t i = 0; i < n; ++i)
        x[i] = static_cast<host_fp8_t>(mode == 'R' ? dist(gen) : 0.5f);
};
auto prepare = [&](const char* tag) {  // 本例 batch=1
    fill(host_a.get(), size_t(M)*K, tag[0], 17);
    fill(host_b.get(), size_t(N)*K, tag[1], 29);
};
```

保留一次性分配，把原来的 `shuffle_b` 和 A/B 上传移入换组循环。每窗依次执行 `prepare("CC")` → `shuffle_b` → 上传 → 同步 → 预热及计时；换窗时首步改为 `prepare("RR")`、`prepare("RC")` 或 `prepare("CR")`。每窗按种子重建相同的值，绝不在 launch 间抽样。

| A 输入 ＼ B 输入 | C | R |
|---|---|---|
| C | CC：基线 | CR：只换 B |
| R | RC：只换 A | RR：两边都换 |

1. 用**未预排**的量化值做独立 FP32 参考：每 128 个 K 的点积乘 `SFA[g,m] × SFB[n/128,g]`（整数索引）再求和。CC 应全为 2048。逐组检查非有限值、最大误差和预设容差；先用非均匀数据和非单位 scale 验证寻址。失败不计时。
2. 分配一次，换组时在窗口外把预排数据写回**同一组设备地址**，同步后重新预热。主实验反复读同一份数据。另开一轮固定大小的缓冲区环，各组用相同地址序列、相同内容副本，只改变复用距离；不要只给 R 组轮换。
3. 再换几个种子，最后用脱敏的真实激活、权重及其量化 scale 复测，单列结果。要排除 scale 影响，可固定真实 scale 重做四格；不要与单位 scale 组混算。

## 3. 对齐稳态、计时和遥测

另开终端，设同一 `BDF`。确认本机支持以下选项后，从预热前采到最后一次同步后，再按 Ctrl-C 停止：

```bash
run_dir=$(mktemp -d ./mi355x.XXXXXXXX) &&
    echo "$run_dir/telemetry.csv" &&
    amd-smi monitor -g "${BDF:?}" --power-usage --temperature --gfx --mem --violation --watch 1 --csv > "$run_dir/telemetry.csv"
```

先看时间戳、实际更新周期和字段单位。没有可靠时间戳时，改用 AMD SMI API 逐样本打与 host 一致的单调时钟时间戳；不要按 CSV 行号对齐。`amd-smi metric -g "$BDF" --energy` 仅用于检查能量支持及单位。

**在同一进程改 `benchmark_kernel` 外层**，复用事件和设备内存。用各组短跑的 `avg_time`（ms）取最小值 d，固定 `L = ceil(30000 / d)`。预热另做，计时调用改为 `benchmark_kernel<GemmTraits>(kargs, grid, block, 0, L)`，把下列打点放在函数内事件两侧。目标约 30 秒、至少 20 个有效更新；不足则全组增大 L。伪代码：

```text
每个窗口：装入该组数据 → 同步 → 连续预热到稳态
          同步；读能量 E0 并记时；记主机 t0；同一 stream 录 start 事件
          连续提交 L 次同一 GEMM（中间不做拷贝、打印、逐次同步）
          录 stop 事件并等待完成；记主机 t1；读能量 E1 并记时
          保存组名、次序、L、t0/t1、两次能量读数及事件间隔；检查错误
```

- **预热**：先连续跑约 30 秒，看其中最后两段相邻的 10 秒均值，如 GFXCLK 差 <1%、热点温差 <1°C 且无持续漂移才开始。各组按同一规则匹配起温；不稳就延长或重做。
- **配对**：先 CC 对 RR，再 CC 对 RC、CC 对 CR，最后固定一侧为 R 复核另一侧效应。每个对比把两个条件记作 A/B（不是矩阵名），跑 `AA → AB → BA`，下一轮反转 AB/BA 顺序，至少 5 轮。每一字母都是完整窗口，AA 测本底噪声。
- **时间与频率**：`μs/GEMM = 1000 × HIP 事件间隔(ms) / L`。用同窗 `[t0,t1]` 内的稳定样本按实际时间加权，报 GFXCLK（MHz）均值、低分位，及 GFX busy、MCLK、功率（W）、温度、违限比例。不要用峰值频率或把主机时间当 GPU 时间。
- **能量**：首选同设备同范围累计量，`J/GEMM = (E1−E0) / L`（已换算为 J；原始计数差若乘分辨率得到 μJ，再除 10⁶）。核查读数时间紧贴窗口、无回绕或重置。无计数则对同窗功率按 `Σ W × Δ秒` 积分再除 L，注明估算。边界误差大、掉样或混入预热就重测；整卡能量不能归给共享分区。

## 4. 怎么判，下一步做什么

逐对算 `100% × (B/A − 1)`，报中位数、四分位距和 AB/BA 各自方向；违限率报百分点差。预先约定例如：两种顺序同向、至少 8/10 对同向且中位差绝对值超过同指标 AA 最大绝对差，才进入下一步。否则报未分辨，检查漂移、补轮次。零基准用绝对差。

| 同窗证据 | 判断与反证 |
|---|---|
| 换输入后 busy 仍高，功率接近同一上限，PVIOL 上升、GFXCLK 下降且耗时增加 | 支持功率受限。即使瓦数持平，也可能是在上限处降频；换种子、轮换地址再验。不能由此定位到 MFMA 内部翻转。 |
| TVIOL、热点或 HBM 热限制随时间升高 | 先排热因素，匹配起温并反转顺序；功率和热限制可同时出现。 |
| LOW_UTIL 增多，或频率不变但变慢 | 另跑诊断，查提交空洞、HBM 流量、缓存命中、等待与周期数；仅低频或仅高瓦数都不算功率降频证据。 |

**区分频率与周期**：同负载、同一时钟域下，`Y = μs/GEMM × 稳态 GFXCLK (MHz)` 近似每次 GEMM 经过的参考周期数。耗时上升而 Y 基本不变，先查降频；Y 也上升，另查额外工作和等待。Y 不是硬件计数器，也不能证明因果。平均功率低于上限时仍可能存在瞬态或电气限制，缺少对应遥测不能确认。

按 [AMD SMI 违限定义](https://rocm.docs.amd.com/projects/amdsmi/en/docs-10.2.0/conceptual/gpu-violations.html)，PVIOL/TVIOL 是功率/热限制时间占比，不是掉频百分比。分清区间比例、瞬时标志和累计计数。能读到时查每个 XCP/XCC 的频率、负载、功率/热限频和低利用率，另核对节点功率管理（NPM）、共享预算和邻卡；不要把整卡均值当每个 XCC 的读数。`N/A`、`max_uint`、不支持和缺样均记未知，不填 0；缺少归因证据只报相关性。

**可选：测顺序而不改指令。** 从实际 MFMA 消费顺序反推输入位置，只在一侧填等量的两个有限片段 X、Y，另一侧不动。比较周期重复的 `XXYY` 与 `XYXY`，算上末尾 Y 到下一轮 X，每四步分别切换 2、4 次。保持同 CO、地址和 scale，各验参考；若复用关系不允许独立映射就跳过。改指令顺序、寄存器或流水会产生新二进制，另做实现 A/B。

## 5. 真实收益与迁移

可先试一个候选：把相互独立的 MFMA 输出累加器从逐行遍历改成蛇形遍历（相邻行方向相反），每个输出的 K 累加顺序不变。原版与候选必须在**相同真实输入、精度和工作量**下通过参考校验，各自登记 CO。对照反汇编核实顺序、指令数和寄存器溢出（spill），再配对测稳态时间。

用实测 `s = 旧耗时 / 新耗时`，不要拿频率比替代；新增指令和等待也耗周期。只把基线关键路径中**未被重叠隐藏**且确实加速的部分计入占比 p：`新总时间 / 旧总时间 ≈ 1 − p + p/s`。

算例：仅当周期数相同，1200 → 1300 MHz 才对应 `s = 1300/1200`。若 `p = 60%`，总时间比约 0.95385，即**时间 −4.62%，速度 +4.84%**。这不是实测值。

最终固定模型、批量、请求序列、并发、输入/输出长度和并行配置，按相同顺序配对重放。确认实际命中候选，计入量化、预排、通信和调度；比较正确性、吞吐、首 token 与逐 token 延迟（含 p95）、`J/token = 同窗所有参与卡能量之和 / 完成的输出 token 数`。未越过 E2E 噪声或违反延迟/能耗预算，不宣称上线收益。

**MI450 单独迁移**：核实目标 SKU 和 ISA，按 WMMA 重新验证 lane 映射、pack、scale 和同步。新建该卡自己的基线，重跑四格及真实 E2E；不套用 MI355X 的频率、计数器或结论，不做跨 SKU 排名。

### 每轮记录（复制填写）

```text
设备代号/分区/版本/上限/起温：____    kid/CO 哈希/布局/scale：____
形状/输入/种子/地址策略/参考误差：____    顺序/L/窗口/有效样本：____
μs/GEMM、MHz、busy、W、°C、PVIOL/TVIOL、J/GEMM：____
AA 噪声/配对差与离散度/反序结果：____    证据编号/缺失项：____
真实 E2E、p95、J/token：____    支持/未分辨/拒绝及原因：____
```

### 背景证据的边界

- [ZYFA 表 V](https://arxiv.org/html/2611.07496v1#S3.T5) 是 **MI355X** 持续负载微基准，不是 MI350X 数据，也不是这里的输入对照实验。
- 仓库 `2437ecd8` 的 [MI450-B0 GEMM Pipeline 第 15 页](./MI450-B0%20GEMM%20Pipeline.pptx) 与 [MI450_FP4_GEMM_Sharing_v1 第 15 页](./MI450_FP4_GEMM_Sharing_v1.pdf) 是同一张表，只作为提出问题的线索，不算两份独立验证。
