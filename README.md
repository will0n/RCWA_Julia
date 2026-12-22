# RCWA_Julia · 单层一维光栅

本项目使用 Julia 实现单层一维光栅的严格耦合波分析（RCWA），提供 TE、TM 单点计算和 GPU 批量扫描。

## 安装与测试

CUDA 和 MKL 的根环境需要 Julia 1.12、支持 CUDA 的 NVIDIA GPU 和支持 MKL 的 x86-64 环境。在仓库根目录运行

```powershell
julia --project=. -e "using Pkg; Pkg.instantiate()"
julia --project=. --threads=16 test/scan_eigen.jl
julia --project=. test/partial_eigen.jl
julia --project=. test/ipt.jl
julia --project=. test/propagation.jl
julia --project=. test/tm.jl
```

根环境用于 CUDA 与 MKL 主路径。测试需要可用的 CUDA 设备。Apple 芯片请使用下方的 [Apple 独立环境](#apple-独立环境)。其他专项实验的运行方式见 [基准说明](benchmarks/README.md)。

## 使用

在 Julia 中从仓库根目录加载

```julia
include("rcwa_CUDA.jl")

# 周期、填充率、深度、脊/槽折射率、入射/出射折射率
params = (1f0, .37f0, .21f0, 1.65f0, 1.1f0, 1f0, 1.2f0)
rte, tte = fast_rcwa_TE(params..., .71f0, .11f0, 40, 5)
rtm, ttm = fast_rcwa_TM(params..., .71f0, .11f0, 40, 5)

waves = collect(range(.68f0, .74f0; length=128))
angles = fill(.11f0, length(waves))
R, T = fast_rcwa_TM(params..., waves, angles, 40, 5)
Rte, Tte = fast_rcwa_TE(params..., waves, angles, 40, 5)

# GPU 特征求解与批量传播
Rgpu, Tgpu = fast_rcwa_TM(params..., waves, angles, 40, 5; eigensolver=:jacobi)
Ript, Tipt = fast_rcwa_TE(params..., waves, angles, 40, 5; eigensolver=:ipt)
```

波长、周期和深度使用相同长度单位，角度使用弧度。N 为傅里叶级次上限，Nc 为保留的中心级次上限，输出含 `2Nc+1` 个级次。扫描按波长和角度的下标配对，GPU 输出矩阵的每列对应一个点。全阶计算可调用 `rcwa_TE` 或 `rcwa_TM`，也可令 Nc=N。

特征求解默认使用 MKL（`:cpu`）。批量计算可设置 `workers` 并使用 Julia 多线程。TE 可选择 `eigensolver=:ipt` 或 `:jacobi`，TM 可选择 `:jacobi`，GPU Jacobi 支持 N ≤ 40。TM 默认使用 Li 逆规则（`factorization=:li`），可用 `:strict` 对照旧版离散，或用 `:direct_p` 比较直接乘积。

物理参数使用 Float32，级次使用整数。TE 的 IPT 适用于 2 ≤ N ≤ 40 且 Nc ≤ min(9,N)，未通过验收的点自动回退到 GPU Jacobi。当前实现面向实数正折射率。高对比材料和截止附近应检查 N、Nc 的收敛性。更多接口见[求解器说明](experimental/README.md)。

## CPU 版 MKL 求解器

[rcwa_MKL.jl](rcwa_MKL.jl) 可在不使用 GPU 的环境中独立运行。请在新的 Julia 会话中加载，避免与 CUDA 版同名方法相互覆盖。物理参数应统一使用 Float32 或 Float64，衍射效率返回 Float64 向量。

```julia
include("rcwa_MKL.jl")
args = (1.0, .37, .21, 1.65, 1.1, 1.0, 1.2, .71, .11)
r, t = fast_rcwa_TM(args..., 40, 5)
q, W = modes_TM(1.0, .37, 1.65, 1.1, 1.0, 1.2, .71, .11, -40, 40)
```

MKL 脚本的 TM 衍射效率采用直接乘积算子 E(KPK−I)。快速版先裁剪变换基中的模态，再乘前导 Cholesky 子块。与 CUDA 版比较时，应注意 CUDA 默认使用 Li 逆规则，且快速版的截断顺序不同。全阶对照可选 CUDA 的 `factorization=:direct_p`。

`modes_TE` 返回单位范数向量。`modes_TM` 使用严格算子 E(KE⁻¹K−I)，按 vᵀPv=1 归一化，P 是逆介电常数的傅里叶卷积矩阵。运行 `julia --project=. test/mkl.jl` 验证 CPU 版。

## Apple 独立环境

在 macOS 上从仓库根目录运行以下命令。两个脚本分别在独立的 Julia 会话或模块中加载，避免同名方法相互覆盖。Apple 环境使用 AppleAccelerate、Metal 和 ToeplitzMatrices，本轮批量扫描在 Apple M4 Pro、Julia 1.13.5 上验证。

```sh
julia --project=apple -e 'using Pkg; Pkg.instantiate()'
julia test/dynamic_loading.jl
julia --project=apple test/appl.jl
julia --project=apple --threads=4 test/metal.jl
julia --project=apple --threads=4 benchmarks/apple_compare.jl
julia --project=apple --threads=4 benchmarks/apple_precision.jl
julia --project=apple benchmarks/apple_modes.jl
```

不同 N、Nc 及扫描点数下的速度和精度见 [Appl Float32 精度报告](benchmarks/REPORT_APPLE_PRECISION.md)、[新旧版对照](benchmarks/apple_precision.csv) 和 [Metal 对照](benchmarks/apple_refined.csv)。[上一轮 Li 基准](benchmarks/REPORT_APPLE_LI.md) 保留了修正前的数据。

[rcwa_appl.jl](rcwa_appl.jl) 支持 Float32、Float64，参数类型应统一。配对扫描返回两个 Float64 矩阵，每列对应一个点。Float32 输入时特征分解和传播使用单精度。Appl 衍射效率计算在截断之前，利用原矩阵残差联合修正最低的至多 7 个模态。该修正不改变 N 和 Nc，也不能替代截断收敛检查。每次扫描内共享几何矩阵，TM 的 Cholesky 分解及二次式系数只计算一次，各任务独立复用求解缓冲区。用 `workers` 指定任务数，默认为 1。

为兼容 MKL，TM 单点省略关键字时保留旧算法（`:legacy`，直接乘积、先截断再还原场）。**批量 TM 默认采用 `:li`**。要与批量结果对照，单点请显式指定 `factorization=:li`。两种接口都支持 `:li`、`:strict` 和 `:direct_p`，这三种方式均先恢复物理场再截断，与 Metal 一致。

```julia
include("rcwa_appl.jl")
params = (1., .37, .21, 1.65, 1.1, 1., 1.2)
waves = collect(range(.68, .74; length=128))
angles = fill(.11, length(waves))
workers = min(4, Threads.nthreads())
R, T = fast_rcwa_TM(params..., waves, angles, 20, 5; workers)
r, t = fast_rcwa_TM(params..., waves[1], angles[1], 20, 5; factorization=:li)
Rte, Tte = fast_rcwa_TE(params..., waves, angles, 20, 5; workers)
```

[rcwa_metal.jl](rcwa_metal.jl) 接受与 CUDA 版相同的 Float32 单点和配对扫描参数，返回 Metal 设备向量或矩阵。默认用 AppleAccelerate 求特征对，用 Metal 批量组装和求解边界系统。可选的 Jacobi 和 TE IPT 也在 GPU 运行，范围与上文 CUDA 版一致。TM 的几何预计算和二次式组装在 CPU 使用 Float64，默认采用 Li 逆规则，恢复物理场后截断。对照 Appl 批量版时保持相同的 `factorization`。旧 Metal 脚本的 TM 离散可用 `:strict` 对照。

```julia
include("rcwa_metal.jl")
params = (1f0, .37f0, .21f0, 1.65f0, 1.1f0, 1f0, 1.2f0)
waves = collect(range(.68f0, .74f0; length=128))
angles = fill(.11f0, length(waves))
r, t = fast_rcwa_TM(params..., .71f0, .11f0, 40, 5)
R, T = fast_rcwa_TE(params..., waves, angles, 40, 5; eigensolver=:ipt)
Rtm, Ttm = fast_rcwa_TM(params..., waves, angles, 40, 5; eigensolver=:jacobi)
r_host = Array(R)   # 11 个级次 × 128 个扫描点
```

## 历史脚本与报告

原 `master` 分支的 Float64 CUDA 脚本原样保存在 [legacy/rcwa_CUDA.jl](legacy/rcwa_CUDA.jl)。旧版 CUDA 调用若依赖 Float64 签名或 `modes_TE`，请使用该版本。

性能与精度数据见 [TM 报告](benchmarks/REPORT_TM.md)、[TE 扫描报告](benchmarks/REPORT_SCAN_EIGEN.md)、[IPT 报告](benchmarks/REPORT_IPT.md)和[传播报告](benchmarks/REPORT_PROPAGATION.md)。历史测量对应报告记录的版本与默认设置。

许可证见 [LICENSE](LICENSE)。
