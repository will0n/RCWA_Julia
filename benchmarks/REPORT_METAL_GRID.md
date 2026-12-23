# M4 Pro 二维扫描边界求解优化

在 main 的 `1b75728` 基础上测试。使用 [PR #5 的同一算例](REPORT_APPLE_GRID.md)，周期和深度各 100 个，正角一级 Littrow，N=15，输出 −2:2，TM 显式 Li，batch_size=1024。M4 Pro 14 核 CPU、20 核 GPU，macOS 26.7.1，Julia 1.13.5，Metal.jl 1.13.0，AppleAccelerate 0.5.1，14 个 Julia 工作线程，BLAS 单线程。

## 瓶颈

以 TE Jacobi 全阶为例，各阶段单独同步，预热 3 次后取 15 次中位数。时间含提交与等待，不宜直接相加。

| 阶段 | 工作量 | 原版 ms | 优化后 ms |
|---|---:|---:|---:|
| 模态 | 100 个周期 | 1.246 | 1.292 |
| 传播因子 | 1024 点 | 0.227 | 0.221 |
| 边界系统组装、消元、回代与效率 | 1024 点 | 13.906 | 2.812 |
| 输出级次收集 | 1024 点 | 0.149 | 0.147 |

每个周期只做一次模态准备，但每个深度仍需解一个复数边界系统。原版全阶每组 64 个线程，单线程依次搜索主元，每个活跃线程串行更新一列，消元后期活跃列越来越少。截断时仍为每组预留 62×63 个 ComplexF32，约 30.5 KiB，限制了同时驻留的线程组数。每批还会读回状态并等待 CPU。

[优化实现](../apple/propagation.jl) 对 Nc=5–15 的网格用 32 个 SIMD 通道并行选主元，同值取第一行。先交换行并缓存每列复数乘数，再分条带更新子矩阵。回代由一个 SIMD 组完成，每个通道最多处理两行。按系统大小分配 22、38 或 62 行共享内存，分别使用 128、128、320 个线程。非 32 通道设备保留通用消元。网格复用批缓冲，最后一次性检查每点状态，代价为每个网格点额外保存一个 Int32 状态。单点、配对扫描、CPU 和 CUDA 算法不变。

## 整网格耗时

独立模块加载新旧版本。每组预热 3 次，随机交错 9 次，报告中位数（ms）。包含输入处理、模态、所有传播批次、状态检查、输出写入和 Metal 结束同步，验证下载在计时外。

| 偏振 | Nc | Accelerate F64 | Metal CPU 特征求解 原→新 | Metal Jacobi 原→新 | Jacobi 加速 |
|---|---:|---:|---:|---:|---:|
| TE | 15 | 38.35 | 138.44 → 28.34 | 137.58 → 27.20 | 5.06× |
| TE | 9 | 18.13 | 72.51 → 8.18 | 71.20 → 7.11 | 10.01× |
| TE | 5 | 6.14 | 37.87 → 4.83 | 37.35 → 4.18 | 8.94× |
| TM | 15 | 40.12 | 137.28 → 27.92 | 136.80 → 27.35 | 5.00× |
| TM | 9 | 18.41 | 73.59 → 9.39 | 71.47 → 7.30 | 9.80× |
| TM | 5 | 6.20 | 38.71 → 5.65 | 37.49 → 4.32 | 8.69× |

TE 的 IPT 入口在 Nc=5、9 时分别从 37.63、71.71 ms 降至 4.71、7.42 ms。此 Littrow 算例按既有验收规则会由 GPU Jacobi 接管。Metal 使用 Float32，TM 几何和二次式仍在主机使用 Float64。跨后端计时同时受精度和硬件影响。

14 组 Metal 新旧结果逐元素相等，共比较 140 万个 DR/DT 效率值。全阶 Jacobi 相对同阶 Accelerate 的最大 DR/DT 绝对差为 TE 1.99e-7 / 1.85e-6、TM 2.68e-7 / 2.17e-6，能量偏差分别不超过 1.25e-6、1.52e-6。截断会产生额外物理误差，不能从同阶一致性推断已收敛。

[原始样本](results_metal_grid/samples.csv) · [分位数及误差](results_metal_grid/summary.csv) · [原版分段](results_metal_grid/before.csv) · [优化后分段](results_metal_grid/after.csv)

[回归摘要](results_metal_grid/tests.log)共 2,424 项通过，包括 701 项新增 Metal 检查和 82 项基准检查。

## 复现

```sh
base=$(mktemp -d)
git archive 1b75728 apple common cpu rcwa_metal.jl | tar -x -C "$base"
julia --project=apple --threads=auto benchmarks/metal_stages.jl "$base"
julia --project=apple --threads=auto benchmarks/metal_stages.jl
julia --project=apple --threads=auto benchmarks/metal_grid_compare.jl "$base"
julia --project=apple --threads=auto test/metal.jl
julia --project=apple --threads=auto test/grid.jl
julia --project=apple --threads=auto test/full_wrappers.jl
julia --project=apple --threads=auto test/namespaces.jl
```
