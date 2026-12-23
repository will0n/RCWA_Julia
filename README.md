# RCWA_Julia · 单层一维光栅

本项目使用 Julia 实现单层一维光栅的严格耦合波分析（RCWA），提供 TE、TM 单点计算和 GPU 批量扫描。

## 安装与测试

主实现需要 Julia 1.12、支持 CUDA 的 NVIDIA GPU 和支持 MKL 的 x86-64 环境。在仓库根目录运行

```powershell
julia --project=. -e "using Pkg; Pkg.instantiate()"
julia --project=. --threads=16 test/scan_eigen.jl
julia --project=. test/partial_eigen.jl
julia --project=. test/ipt.jl
julia --project=. test/propagation.jl
julia --project=. test/tm.jl
```

根环境用于 CUDA 与 MKL 主路径。测试需要可用的 CUDA 设备。其他专项实验的运行方式见 [基准说明](benchmarks/README.md)。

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

MKL 的 `rcwa_TM`、`fast_rcwa_TM` 和 `modes_TM` 与 CUDA 的 TM 求解器采用相同的因子分解选项，默认使用 Li 逆规则（`factorization=:li`）。也可选 `:strict` 或 `:direct_p`。快速版先在完整傅里叶基中恢复物理模态，再保留中心行。旧版的 `:direct_p` 算子可用显式参数选择，截断顺序统一使用新版。详见 [MKL 速度和精度对照](benchmarks/REPORT_MKL_TM.md)。

`modes_TE` 返回单位范数向量。`modes_TM` 按 vᵀPv=1 归一化，P 是逆介电常数的傅里叶卷积矩阵。运行 `julia --project=. test/mkl.jl` 验证 CPU 版，有 NVIDIA GPU 时可另运行 `julia --project=. test/mkl_cuda.jl` 交叉验证。

## 历史脚本与报告

原 `master` 分支的 Float64 CUDA 脚本原样保存在 [legacy/rcwa_CUDA.jl](legacy/rcwa_CUDA.jl)。旧版 CUDA 调用若依赖 Float64 签名或 `modes_TE`，请使用该版本。根目录的 `rcwa_appl.jl` 和 `rcwa_metal.jl` 也保留为历史脚本。请在独立 Julia 会话中运行，避免同名函数相互覆盖。Apple 平台脚本需另行配置 AppleAccelerate 或 Metal。

性能与精度数据见 [TM 报告](benchmarks/REPORT_TM.md)、[TE 扫描报告](benchmarks/REPORT_SCAN_EIGEN.md)、[IPT 报告](benchmarks/REPORT_IPT.md)和[传播报告](benchmarks/REPORT_PROPAGATION.md)。历史测量对应报告记录的版本与默认设置。

许可证见 [LICENSE](LICENSE)。
