# TE/TM 周期与深度的二维扫描

`rcwa_TE_grid` 和 `rcwa_TM_grid` 返回周期 × 深度 × 输出级次的 DR、DT。各后端共用[参数验证和入射角计算](../common/grid.jl)。MKL 和 AppleAccelerate 共用 [CPU 网格循环](../cpu/grid.jl)，CUDA 和 Metal 共用[逐周期模态准备](../common/device_grid.jl)。后续 [Mac 原生测试](REPORT_APPLE_GRID.md) 覆盖了 AppleAccelerate 和 Metal。

## 算例和计算方法

采用周期 604:4:1000 nm、深度 304:4:700 nm，波长 632.8 nm，f=0.3，nr=n2=1.457，ng=n1=1。角度为正角一级 Littrow，即 θ=asin(λ/(2n₁p))。使用 N=Nc=15 的 31 阶模态和 62 阶复数边界系统，输出 −2 到 +2 级。第 3 个切片是零级。TM 使用 Li 逆规则。所有对照保持相同阶数。

每个周期只计算一次模态，随深度变化的传播因子和边界系统仍逐点更新。每个偏振从 10,000 个本征问题降至 100 个，边界系统仍有 10,000 个。CPU 按周期分派任务，复用四个边界块与求解缓冲。GPU 按周期索引共享模态，按深度和周期把系统展平后分块，默认每批最多 1,024 个系统。全网格的模态数组仅随周期数增长。CUDA 复用原批量 LU 和前后代内核，Metal 每个线程组处理一个边界系统。

## 测量条件

基线为提交 `aab516c` 的标量 `rcwa_TE` 和 `rcwa_TM`，从独立目录与 Julia 模块加载。MKL 使用 Float64、16 个 Julia 线程、单线程 BLAS。旧版与新版均按周期并行。CUDA 使用 Float32，旧版按点串行调用，直接在显存提取对应级次；新版分别使用默认 CPU 特征求解器（16 个工作线程）和 GPU Jacobi。输出留在各自设备。对照包含模态、全部边界求解、传播与结果写入，不含编译、绘图和验证下载。CUDA 墙钟时间包含结束同步。

在 RTX 4070、Julia 1.12.5、CUDA.jl 5.11.3 上测量，未锁频。MKL 和新 CUDA 全网格分别预热 2 次并交错测量 5 组。原 CUDA 先用均匀选取的 10×10 子集预热并交错对照，再独立测量完整网格 3 次。表中为实测中位数，不从子集推算。

## 完整 100×100 网格

单位 ms。CUDA 默认仍由 CPU 求特征对。Jacobi 列只列出新版时间，不将更换求解器的效果混入同后端加速比。

| 偏振 | 平台 | 旧逐点 | 新网格，默认求解器 | 加速比 | 新网格，Jacobi |
|---|---|---:|---:|---:|---:|
| TE | MKL | 1,232.78 | 42.43 | 29.1× | — |
| TM | MKL | 662.49 | 41.58 | 15.9× | — |
| TE | CUDA | 11,772.25 | 21.52 | 546.9× | 15.70 |
| TM | CUDA | 7,748.32 | 14.64 | 529.4× | 13.98 |

CUDA 的加速包括减少主机调用、同步、分配和特征求解次数。旧版对小矩阵逐点发射的代价很大。与同一任务最快的新版 MKL 比较，CUDA Jacobi 的 TE 和 TM 分别约快 2.70 和 2.98 倍。具体数值取决于设备、线程配置和批大小。

## 精度

表中为 10,000 点、每点 5 个级次上的最大绝对差。效率以 0–1 为单位。这里验证对原有离散模型的复现，未推断 N=15 的物理解已收敛。

| 偏振 | 新版 | 对照 | DR | DT |
|---|---|---|---:|---:|
| TE | MKL | 旧 MKL | 2.60e-16 | 1.44e-15 |
| TM | MKL | 旧 MKL | 1.18e-16 | 7.77e-16 |
| TE | CUDA 默认 | 旧 CUDA | 2.57e-7 | 1.19e-6 |
| TM | CUDA 默认 | 旧 CUDA | 7.64e-8 | 4.17e-7 |
| TE | CUDA 默认 | 旧 MKL | 2.42e-6 | 2.55e-5 |
| TM | CUDA 默认 | 旧 MKL | 2.69e-7 | 1.41e-6 |
| TE | CUDA Jacobi | 旧 MKL | 1.88e-7 | 1.42e-6 |
| TM | CUDA Jacobi | 旧 MKL | 2.43e-7 | 2.23e-6 |

网格专项 1,243 项检查通过，包括三个 TM 因子分解、固定和逐周期角度、非单位入射折射率、零深度、重复级次、非整批分块和工作线程一致性。已有 MKL 523 项、CUDA 联合测试 4,052 项、MKL/CUDA 交叉测试 48 项也通过。Apple 平台可运行 `julia --project=apple --threads=auto test/grid.jl`。

## 快速接口与输出级次

保持周期、深度、N=15 和 `orders=-2:2` 不变，在网格关键字中加上 `Nc=5`，即可使用快速截断。这个设置将边界系统从 62 阶缩至 22 阶。本机 CUDA Jacobi 对周期下标 1、25、50、75、100 和深度下标 1、50、100 的组合抽查了 15 点。与对应标量 `fast_rcwa_TE` 和 `fast_rcwa_TM` 结果中的 `4:8` 行比较，DR 和 DT 合并最大绝对差为 TE 0、TM 1.79e-7。

对所有 10,000 点，使用同一 GPU Jacobi 后端比较 Nc=5 与 Nc=15，TE 的最大 DR/DT 差为 1.55e-5 / 6.62e-5，TM 为 3.35e-4 / 1.42e-3。此处的差值来自模态截断，与上表中保持全阶的传播优化对照分开计算。若只想少返回几个级次，保留默认 Nc=N 即可。

## 复现

```powershell
$base = Join-Path $env:TEMP 'rcwa-base-aab516c'
New-Item -ItemType Directory -Path $base
git archive --format=zip -o "$base\base.zip" aab516c
Expand-Archive -LiteralPath "$base\base.zip" -DestinationPath $base
julia --project=. --threads=16 test/grid.jl
julia --project=. --threads=16 benchmarks/grid.jl $base
```

[示例](../examples/littrow_te.jl) · [计时汇总](results_grid/summary.csv) · [原始计时](results_grid/samples.csv) · [逐点误差](results_grid/accuracy.csv) · [环境与源码哈希](results_grid/environment.toml) · [测试摘要](results_grid/tests.log)

误差 CSV 的 full 为新版对旧 MKL，full_cuda 为新版对旧 CUDA，sample 为 10×10 子集对旧 CUDA。
