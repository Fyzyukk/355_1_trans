# Shuffle mode V4 · gfx1250 IOD Pack

基线：AITER `1bba3f6fa03caf95ebc0001ecc570151de82b412`。开发时先 `git apply shuffle_mode_v3.patch`，再修改分发、IOD 实现及测试。发布的 `shuffle_mode_v4.patch` 是相对干净基线的完整补丁，包含测试，**不要叠加到 V3**。在干净的基线仓库运行 `git apply --check /path/to/shuffle_mode_v4.patch` 和 `git apply /path/to/shuffle_mode_v4.patch`，或直接使用本包对应路径的两个 Python 文件。

## 接口

```python
shuffle_weight_gfx1250(w)                                       # 原版 2D / 3D，不需要 tile
shuffle_weight_gfx1250(w_bf16, 'iod', tile=(128, 256))          # kid 666：S=2
shuffle_weight_gfx1250(w_bf16, 'iod', tile=(512, 256))          # BK128：S=8
shuffle_weight_gfx1250(w_fp8, 'iod_shuffle', tile=(512, 128))   # BK128：S=4
shuffle_weight_gfx1250(w_fp4, 'iod_shuffle', tile=(512, 64))    # packed BK128：S=2
shuffle_weight_gfx1250(w_fp4, 'iod', tile=(512, 128))           # packed BK256：S=4
```

- 两个 IOD 模式输入均为原始连续二维 CPU 或 CUDA（含 ROCm）权重 `[N,K]`，packed FP4 为 `[N,K/2]`。输出同设备连续 `uint8 [NT*KT*S,16384]`。FP16/BF16 仅 `iod`（RowNK），FP8 E4M3FN/FNUZ、E5M2/FNUZ、packed FP4 `float4_e2m1fn_x2` 和 `uint8` 还可用 `iod_shuffle`。不量化、不拆 nibble、不处理 scale。
- IOD 必传仅关键字参数 `tile=(BN, BK_bytes)`，均为正整数。`BK_bytes` 是一个 K 步每行占用的**字节数**，不根据 dtype 猜测。`width=BK_bytes` 必须是 16 的倍数且整除 16384，`R=16384//width` 为每块行数，`BN` 必须整除成 `S=BN//R` 个完整块。融合模式另要求 `R%16==0`。
- N 和行总字节数 K_bytes 必须为正且分别整除成完整的 `NT=N//BN` 和 `KT=K_bytes//width` 个 tile，`NT%8==0`、`KT%2==0`，不补尾。按 `MI450-OPUS-IOD.md` §5 对应 1×4 Cluster、全局 K 坐标。GEMM reader 要使用相同的 tile、块内顺序和布局版本；换配置时应重打包或选取对应缓存。
- `aiter/ops/shuffle.py`：L101–115 签名和分发，L117–141 保留原版主体，L144–159 反向索引和一次 `aten.index.Tensor_out`，L162–218 校验与分块，L219–223 视图和融合。输入视图 `[NT,KT,S,R,width]`，融合时拆为 16 行 × 16 B 后交换中间两维。除输出外只需按块计的索引张量，不生成整张 Shuffle 副本。

## 验证

从仓库根或解压目录运行 CPU 测试（只加载源码中的三个函数，不导入 AITER 及其 GPU 探测）：

```bash
env -u AITER_TEST_IOD_GPU OMP_NUM_THREADS=4 /opt/venv/bin/python -B -m pytest --noconftest --disable-plugin-autoload -p no:cacheprovider -q -rs op_tests/test_shuffle_iod_gfx1250.py
```

本次 CPU 结果：57 passed，15 skipped（仅可选 GPU）。正向 `b_offset` 检查块号无重复、无遗漏；RowNK 对照原始切片，融合对照原版 Shuffle 后的切片，均逐字节。包含 S=1/2/3/4/8、低精度多种字节宽度、错误输入和输出存储检查。BF16 kid 666 用 `[32768,2048]`、`tile=(128,256)`，全 8192 个 16 KiB 块同时对照正向公式与冻结的 V3 双块映射。

GPU 测试未运行。仅在另行授权且外部守护已确认单张目标 ROCm GPU 可见、空闲独占、温度、超时和异常释放措施后，可由守护为单次测试设置 `AITER_TEST_IOD_GPU=1`（去掉上面命令的 `env -u AITER_TEST_IOD_GPU`，加 `-k test_iod_gpu`）。开关不替代守护。测试仅验证字节布局，不验证物理地址连续性或对齐、实际 home、派发、GEMM/TDM、Split-K、性能或功耗。
