# RTX 4070 二维网格边界求解优化

以 `4db8796` 为基线，使用与 [Metal 实验](REPORT_METAL_GRID.md) 相同的 100×100 正角一级 Littrow 网格。周期 604:4:1000 nm，深度 304:4:700 nm，波长 632.8 nm，f=0.3，nr=n2=1.457，ng=n1=1，N=15，输出 −2 到 +2 级，TM 显式使用 Li。batch_size=1024，末批 784 点。

## 实现

- 原 CUDA 路径把完整复数矩阵写入显存，调用 cuBLAS 批量 LU，再启动独立的前后代和效率内核。新路径在一个 CUDA block 内组装增广矩阵、选主元、消元、回代并计算效率。
- 第一个 warp 用 shuffle 归约选主元，每个线程最多检查两行。使用复数实部和虚部绝对值之和，平局取最前行。缓存主行比值后，各 warp 沿列分条更新，每个线程同时负责相距 32 行的至多两个元素。最后由首个 warp 回代。
- 网格内分块复用因子和输出缓冲，直接读取各周期的 W 与 EW，不展开到每个深度。每个点保存一个 Int32 状态码，结束时一次读回。非有限结果、奇异系统均报告按周期优先展平的点号。
- Nc=5、6–9、10–15 分别使用 22、38、62 行共享内存容量，每块 64、128、320 个线程。其他 Nc 及普通单点、配对扫描保留原路径。默认特征求解器仍为 MKL。
- [线程数对照](results_cuda_grid/threads.csv) 固定一批 1024 点 TE 模态，随机交错测量 9 种线程数各 31 次，每种配置先检查与 128 线程结果完全一致。所选配置对应内核中位数为 250、444 和 970 µs。不同尺寸的相邻配置存在波动，未假定这是其他 GPU 上的最优值。

## RTX 4070 实测

Windows，Julia 1.12.5，CUDA.jl 5.11.3，16 个 Julia 工作线程，BLAS 单线程。新旧版本通过独立模块加载，各配置预热 3 次、随机交错 9 次。每格为整张网格的中位毫秒数，旧 → 新（加速倍数）。完整计时包括几何、特征求解、传播、输出和状态检查，结束同步后在计时外下载结果。最后一列预先计算并复用相同的 Jacobi 模态，计入整个传播与输出阶段。

| 偏振 | Nc | CUDA + MKL | CUDA + Jacobi | 仅传播 |
|---|---:|---:|---:|---:|
| TE | 15 | 14.750 → 12.482 (1.18×) | 13.486 → 9.312 (1.45×) | 12.638 → 8.850 (1.43×) |
| TE | 9 | 13.575 → 8.038 (1.69×) | 8.944 → 4.419 (2.02×) | 8.518 → 4.171 (2.04×) |
| TE | 5 | 5.212 → 5.096 (1.02×) | 4.649 → 2.730 (1.70×) | 3.834 → 2.250 (1.70×) |
| TM | 15 | 18.863 → 14.973 (1.26×) | 16.518 → 11.291 (1.46×) | 15.855 → 9.017 (1.76×) |
| TM | 9 | 16.360 → 9.784 (1.67×) | 8.182 → 4.699 (1.74×) | 8.099 → 3.990 (2.03×) |
| TM | 5 | 5.256 → 3.990 (1.32×) | 3.647 → 2.619 (1.39×) | 3.036 → 2.099 (1.45×) |

全阶 Jacobi 的 TE p10–p90 从 12.76–17.62 ms 降至 9.18–10.94 ms，TM 从 13.20–17.91 ms 降至 9.73–11.81 ms。默认求解器的 TE Nc=5 仅快 1.02 倍，分位区间重叠。IPT 入口也测了 TE Nc=5、9，本算例可能触发 Jacobi 回退。不能把整网格加速单独归因于主元选择。

## 精度

14 组端到端对照及 6 组传播对照均通过检查。逐点比较五级 DR、DT，新旧最大绝对差分别为 1.23e-7 和 6.56e-7。新求解器采用不同的消元顺序，结果不逐位相等。

| 全阶 Jacobi | 新旧 DR 差 | 新旧 DT 差 | 新 DR 对 MKL Float64 | 新 DT 对 MKL Float64 | 新最大能量偏差 |
|---|---:|---:|---:|---:|---:|
| TE | 1.06e-7 | 5.36e-7 | 1.84e-7 | 1.45e-6 | 1.01e-6 |
| TM | 1.06e-7 | 4.17e-7 | 2.32e-7 | 2.23e-6 | 1.65e-6 |

参考使用相同 N 和 Nc 的双精度网格，不能据此推断模态截断已收敛。全阶默认 CPU 特征求解路径 TE 的最大 DT 对参考差为 2.55e-5，优化前后基本一致。TM 截断到 Nc=5 时，最大能量偏差约 1.26e-3，新旧版均有这一现象。

[最终计时与误差](results_cuda_grid/tuned/summary.csv) · [原始样本](results_cuda_grid/tuned/samples.csv) · [环境与源码哈希](results_cuda_grid/tuned/environment.toml) · [测试摘要](results_cuda_grid/tuned/tests.log) · [调参前初测，线程数 128/128/256](results_cuda_grid/summary.csv)

## 复现

在仓库根目录运行。需要基线提交和已安装的根 Julia 环境。

```powershell
$base = Join-Path $env:TEMP 'rcwa-base-4db8796'
New-Item -ItemType Directory -Path $base
git archive --format=zip -o "$base\base.zip" 4db8796
Expand-Archive -LiteralPath "$base\base.zip" -DestinationPath $base
julia --project=. --threads=16 benchmarks/cuda_grid_tune.jl
julia --project=. --threads=16 benchmarks/cuda_grid_compare.jl $base
julia --project=. --threads=16 test/cuda_grid_boundary.jl
julia --project=. --threads=16 test/grid.jl
julia --project=. --threads=16 test/propagation.jl
```
