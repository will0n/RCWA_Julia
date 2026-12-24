# RCWA_Julia · 单层一维光栅

RCWA_Julia 用 Julia 计算单层一维光栅各衍射级次的反射率和透射率。求解器分别处理 TE 和 TM 偏振，支持 MKL、CUDA、AppleAccelerate 和 Metal。扫描周期和深度时，每个周期只需求解一次模态，所有深度共享该结果。

## 单点性能与精度

在 8 组一级 Littrow 入射的矩形光栅算例中，本项目的 MKL 求解器相对 RigorousCoupledWaveAnalysis.jl 1.2.0 的通用矢量 ETM 求解器加速 **7.96～21.42 倍**。两者计算的总反射率和总透射率最大绝对差为 **1.47 × 10⁻¹³**。

下表列出周期 600 nm、填充率 0.5 的四组结果。波长为 632.8 nm，光栅深度为 500 nm。两边均使用单线程 CPU 双精度计算，完整保留 `2N+1` 个级次。耗时为 i7-13700K 上预热后 11 次测量的中位数。

| 偏振 | N | 本项目 MKL | 第三方 ETM | 加速比 |
|---|---:|---:|---:|---:|
| TE | 15 | 0.380 ms | 5.029 ms | 13.25× |
| TM | 15 | 0.534 ms | 5.289 ms | 9.91× |
| TE | 40 | 2.041 ms | 34.304 ms | 16.81× |
| TM | 40 | 2.483 ms | 53.193 ms | 21.42× |

为对齐两种实现的离散方式，TM 对照使用 `factorization=:strict`，项目默认仍为 `:li`。第三方接口返回总功率，因此上述精度比较只覆盖各级次求和后的结果。另四组算例、散射矩阵法和 GPU 测量见[完整对照报告](benchmarks/REPORT_EXTERNAL_RCWA.md)。

### 正入射和非 Littrow 斜入射

固定方位角为 0°，每个入射角测试两组光栅（周期 600 nm、填充率 0.5 和周期 800 nm、填充率 0.3）、两个阶数（15、40）及 TE、TM 两种偏振。每组用 9 次交错计时的中位数计算 ETM 与本项目 MKL 的耗时比，再取同一角度下 8 组比值的中位数。

| 入射角 | 中位加速比 | 总反射率、总透射率最大绝对差 |
|---:|---:|---:|
| 0° | 18.87× | 2.27e-13 |
| 10° | 27.08× | 6.48e-13 |
| 20° | 19.65× | 2.26e-13 |
| 35° | 17.86× | 2.35e-13 |

[复现方法与正入射源定义](benchmarks/REPORT_EXTERNAL_RCWA.md#正入射和非-littrow-斜入射) · [32 组实测结果](benchmarks/results_external_rcwa/angles.csv)

### 为什么单点计算更快？

**单偏振求模时，特征矩阵维数减半。** 对于各向同性的一维光栅，只要入射波矢沿槽线的分量为零（槽线沿 y 轴时即 `ky=0`），TE 和 TM 就可以独立求解。这涵盖正入射和入射面垂直于槽线的任意斜入射，包括 Littrow 入射。一般锥形入射下两种偏振可能耦合，不能直接套用这一结论。

设 `M = 2N+1`，第三方通用矢量求解器将两个横向场分量放入同一个 `2M × 2M` 特征问题。本项目只求指定偏振的 `M × M` 特征问题。以 `N=40` 为例，双方都保留 81 个衍射级次，本项目将特征矩阵从 162 × 162 缩小到 81 × 81。稠密全谱分解的主要计算量随矩阵维数的三次方增长，因此维数减半能显著减少计算量。

**求解器还利用了矩阵的对称性。** 对本次无损矩形光栅，[TE 求解器](cpu/te_solver.jl)直接构造实对称特征矩阵，[TM 求解器](cpu/modes.jl)通过 Cholesky 分解把特征问题变换为实对称形式，求解后再还原物理场。两条路径都能调用 MKL 的实对称特征分解例程，减少通用复矩阵求解的开销。

表中的加速比来自完整单点调用，包含建模和边界求解，未单独测量各项优化的贡献。这组测试没有使用部分模态截断、IPT、GPU 或跨深度的模态复用。[二维扫描](benchmarks/REPORT_GRID.md)还可以复用模态，例如 100 个周期 × 100 个深度只需求模 100 次，边界系统仍需逐点求解 10,000 次。

## 安装与测试

核心求解器的 CUDA.jl 兼容范围为 `[5.11, 6.0)` 和 `[6.3, 7.0)`。根项目为[第三方对照测试](benchmarks/REPORT_EXTERNAL_RCWA.md)引入 RigorousCoupledWaveAnalysis 1.2.0，该版本要求 CUDA.jl 5，因此完整根环境目前使用 5.x。双版本回归固定测试 **5.11.3** 与 **6.3.1**，仅在 6.3.1 的临时项目中移除此对照依赖。默认特征求解器仍为 MKL（`:cpu`）。

在有可用 NVIDIA GPU 的机器上运行以下命令。脚本为每个版本复制根 Project.toml 到独立临时目录并启动新进程，核对实际加载的版本和 cuBLAS 命名空间，测试自动选择、单点、TM、IPT、批量传播和二维网格。首次使用可能需要下载依赖。脚本不改写原项目或用户环境的依赖文件。

```powershell
julia --startup-file=no --project=. test/cuda_versions.jl
```

另见[两版本单点及网格性能对照](benchmarks/REPORT_CUDA_VERSIONS.md)。

根环境使用 Julia 1.12 和支持 MKL 的 x86-64 平台，CUDA 路径另需支持 CUDA 的 NVIDIA GPU。在仓库根目录运行

```powershell
julia --project=. -e "using Pkg; Pkg.instantiate()"
julia --project=. --threads=16 test/scan_eigen.jl
julia --project=. test/partial_eigen.jl
julia --project=. test/ipt.jl
julia --project=. test/propagation.jl
julia --project=. test/tm.jl
julia --project=. test/full_wrappers.jl
julia --project=. test/single_point.jl
julia --project=. test/namespaces.jl
```

以上 GPU 测试需要可用的 CUDA 设备。独立 MKL 测试见下文。Apple 芯片请使用下方的 [Apple 独立环境](#apple-独立环境)。其他专项实验的运行方式见 [基准说明](benchmarks/README.md)。

## 加载后端与命名空间

根目录的四个入口只加载各自的模块和[兼容层](common/compat.jl)。可在同一个 Julia 会话中按平台加载多个后端。

| 兼容入口 | 模块 | 主要实现 |
|---|---|---|
| [rcwa_MKL.jl](rcwa_MKL.jl) | `RCWA_MKL` | [cpu/mkl.jl](cpu/mkl.jl) |
| [rcwa_CUDA.jl](rcwa_CUDA.jl) | `RCWA_CUDA` | [cuda/cuda.jl](cuda/cuda.jl) |
| [rcwa_appl.jl](rcwa_appl.jl) | `RCWA_Appl` | [apple/accelerate.jl](apple/accelerate.jl) |
| [rcwa_metal.jl](rcwa_metal.jl) | `RCWA_Metal` | [apple/metal.jl](apple/metal.jl) |

```julia
include("rcwa_MKL.jl")
include("rcwa_CUDA.jl")
args = (1., .37, .21, 1.65, 1.1, 1., 1.2, .71, .11)
r, t = RCWA_MKL.fast_rcwa_TM(args..., 40, 5)
rg, tg = RCWA_CUDA.fast_rcwa_TM(Float32.(args)..., 40, 5; eigensolver=:jacobi)
@assert rcwa_TM === RCWA_MKL.rcwa_TM
```

旧式 `include` 后可以继续直接调用。重复加载同一入口会复用现有模块。已存在的名字保持原绑定，同名函数由最先加载的后端提供。多后端代码建议始终写模块前缀。若希望完全不引入无前缀函数，直接加载表中“主要实现”列的模块文件，如 `include("cuda/cuda.jl")`，随后用 `RCWA_CUDA.rcwa_TE(...)`。

`cpu/` 存放 CPU 标量求解、模态和网格，`cuda/` 存放 TE、TM、传播、Jacobi 与 IPT，`apple/` 存放 Apple 专用实现。`common/` 存放全阶入口、几何、网格与共享内核。`experimental/` 只保留可选实验求解器和旧路径兼容入口。见[重构前后验证](benchmarks/REPORT_LAYOUT.md)。

## 使用

以下示例分别假设在新会话中单独加载对应入口。

```julia
include("rcwa_CUDA.jl")

# 周期、填充率、深度、脊/槽折射率、入射/出射折射率
params = (1f0, .37f0, .21f0, 1.65f0, 1.1f0, 1f0, 1.2f0)
rte, tte = fast_rcwa_TE(params..., .71f0, .11f0, 40, 5)
rtm, ttm = fast_rcwa_TM(params..., .71f0, .11f0, 40, 5)

# 全阶调用直接转发给 fast_rcwa_TE / fast_rcwa_TM，Nc 与 N 均为 15
rfull, tfull = rcwa_TE(params..., .71f0, .11f0, 15; eigensolver=:jacobi)
rli, tli = rcwa_TM(params..., .71f0, .11f0, 15; factorization=:li)

waves = collect(range(.68f0, .74f0; length=128))
angles = fill(.11f0, length(waves))
R, T = fast_rcwa_TM(params..., waves, angles, 40, 5)
Rte, Tte = fast_rcwa_TE(params..., waves, angles, 40, 5)

# GPU 特征求解与批量传播
Rgpu, Tgpu = fast_rcwa_TM(params..., waves, angles, 40, 5; eigensolver=:jacobi)
Ript, Tipt = fast_rcwa_TE(params..., waves, angles, 40, 5; eigensolver=:ipt)
```

波长、周期和深度使用相同长度单位，角度使用弧度。N 为傅里叶级次上限，Nc 为保留的中心级次上限，输出含 `2Nc+1` 个级次。扫描按波长和角度的下标配对，GPU 输出矩阵的每列对应一个点。

四个后端共用[全阶入口](common/full_order.jl)。`rcwa_TE(args..., N; kwargs...)` 等价于 `fast_rcwa_TE(args..., N, N; kwargs...)`，TM 同理。参数类型、可用关键字及默认值由对应的快速入口决定。全阶 TE 选择 GPU IPT 时仍需满足 `2 ≤ N ≤ 9`，不会自动降低阶数。

### MKL 和 CUDA 单点选项

单点特征求解默认仍使用 MKL。MKL 后端的 TE 可显式选择 CPU IPT，适用于只保留少数模态的计算。它会预对角化中心子块，再迭代求低阶模态。全阶、小矩阵、未收敛或未通过残差、正交性和低阶谱检查时使用 MKL 直接求解。回退会有额外开销。

CUDA 单点 TE 和 TM 的 `boundary=:auto` 在 `Nc ≤ 15` 时复用二维扫描的共享内存边界内核。更高阶自动使用 cuBLAS。可用 `boundary=:cublas` 对照原路径，或在支持范围内指定 `:tiled`。此选项仅用于标量输入。详见[单点实测](benchmarks/REPORT_SINGLE_POINT.md)。

```julia
include("rcwa_MKL.jl")
include("rcwa_CUDA.jl")
a = (1., .37, .21, 1.65, 1.1, 1., 1.2, .71, .11)
r, t = RCWA_MKL.fast_rcwa_TE(a..., 40, 5; eigensolver=:ipt)
rg, tg = RCWA_CUDA.fast_rcwa_TE(Float32.(a)..., 40, 5; boundary=:auto)
rm, tm = RCWA_CUDA.fast_rcwa_TM(Float32.(a)..., 40, 5; boundary=:tiled)
```

### CUDA 求解器和配对扫描

CUDA 的单点、全阶、配对扫描和二维网格入口均可显式传入 `eigensolver=:auto`。省略时保持 `:cpu`（MKL）。底层 `te_scan_modes`、`tm_scan_modes` 及 `fast_rcwa_TE_scan`、`fast_rcwa_TM_scan` 对应使用 `backend=:auto`。

| 条件（按顺序） | 自动选择 |
|---|---|
| TE 或 TM，N > 40 | MKL |
| TE，2 ≤ N ≤ 40，且 Nc ≤ 3 | GPU IPT |
| TE，N = 40，且 4 ≤ Nc ≤ 9 | GPU IPT |
| 其他 TE 和 TM | GPU Jacobi |

IPT 未通过验收的点仍由 GPU Jacobi 重算。自动策略根据级次选择，不在运行时测速。TM 默认仍为 `:li`。特征求解选项与单点边界选项 `boundary=:auto` 相互独立。见 [TE/TM 网格实测](benchmarks/REPORT_CUDA_AUTO_GRID.md)。

特征求解默认使用 MKL（`:cpu`）。批量计算可设置 `workers` 并使用 Julia 多线程。TE 可选择 `eigensolver=:ipt` 或 `:jacobi`，TM 可选择 `:jacobi`，GPU Jacobi 支持 N ≤ 40。TM 默认使用 Li 逆规则（`factorization=:li`），可用 `:strict` 对照旧版离散，或用 `:direct_p` 比较直接乘积。

物理参数使用 Float32，级次使用整数。TE 的 IPT 适用于 2 ≤ N ≤ 40 且 Nc ≤ min(9,N)，未通过验收的点自动回退到 GPU Jacobi。当前实现面向实数正折射率。高对比材料和截止附近应检查 N、Nc 的收敛性。更多接口见[求解器说明](cuda/README.md)。

## 周期 × 深度网格

四个入口文件 `rcwa_MKL.jl`、`rcwa_appl.jl`、`rcwa_CUDA.jl`、`rcwa_metal.jl` 都提供 `rcwa_TE_grid` 和 `rcwa_TM_grid`。可通过各自的命名空间调用。

```julia
include("rcwa_MKL.jl")  # 或选择另一个后端
using LinearAlgebra
BLAS.set_num_threads(1)  # 外层按周期并行时，避免 BLAS 嵌套并行
periods, depths = 604:4:1000, 304:4:700
args = (periods, depths, 0.3, 1.457, 1.0, 1.0, 1.457, 632.8, 15)
opts = (; incidence=:littrow, orders=-2:2, workers=Threads.nthreads())
DR, DT = rcwa_TE_grid(args...; opts...)
DRtm, DTtm = rcwa_TM_grid(args...; opts..., factorization=:li)
# 如已安装 Plots
# using Plots
# contourf(depths, periods, 100 .* Array(DT[:,:,3]), xlabel="Depth (nm)", ylabel="Period (nm)")
```

- 两个轴取笛卡尔积。输出为 `(length(periods), length(depths), length(orders))`，级次顺序与 `orders` 一致。CPU 返回 Float64 数组，CUDA 和 Metal 返回设备上的 Float32 数组。
- `incidence=:littrow` 为正角一级 Littrow，θ=asin(λ/(2n₁p))。也可传固定弧度值或与周期一一对应的角度向量。
- 默认 `Nc=N`，保留全阶模态。`orders` 仅筛选输出，默认取 `-Nc:Nc`。若设置小于 N 的 Nc，应检查截断收敛。TM 网格在四个后端统一默认 `:li`，支持 `:strict` 和 `:direct_p`。
- 默认 `workers=1`、`eigensolver=:cpu`。GPU 后端可用 `:jacobi`（N ≤ 40），TE 还支持 `:ipt`（2 ≤ N ≤ 40，Nc ≤ 9）。`batch_size=1024` 限制 GPU 每次传播的系统数，不限制整张网格，模态按周期保留。CPU 按周期分配任务，不使用此显存参数。

[调用示例](examples/littrow_te.jl) · [本机速度及精度报告](benchmarks/REPORT_GRID.md)。Windows 运行 `julia --project=. --threads=auto test/grid.jl`；macOS 运行 `julia --project=apple --threads=auto test/grid.jl`。

在上例的 `opts` 基础上增加 `Nc`，即可采用与 `fast_rcwa_TE`、`fast_rcwa_TM` 相同的模态截断顺序。下面从 31 阶本征问题中保留 11 个模态用于边界匹配，仍然只输出 5 个级次。请用全阶结果检查截断误差。

```julia
fastopts = (; opts..., Nc=5)
DR5, DT5 = rcwa_TE_grid(args...; fastopts...)
DRtm5, DTtm5 = rcwa_TM_grid(args...; fastopts..., factorization=:li)
```

Mac 上的 100×100 对照可运行 `julia --project=apple --threads=auto benchmarks/apple_grid.jl`。详见[基准说明](benchmarks/README.md)。

## CPU 版 MKL 求解器

[rcwa_MKL.jl](rcwa_MKL.jl) 可在不使用 GPU 的环境中独立运行。与 CUDA 同时加载时使用 `RCWA_MKL` 前缀。物理参数应统一使用 Float32 或 Float64，衍射效率返回 Float64 向量。

```julia
include("rcwa_MKL.jl")
args = (1.0, .37, .21, 1.65, 1.1, 1.0, 1.2, .71, .11)
r, t = fast_rcwa_TM(args..., 40, 5)
q, W = modes_TM(1.0, .37, 1.65, 1.1, 1.0, 1.2, .71, .11, -40, 40)
```

MKL 的 `rcwa_TM`、`fast_rcwa_TM` 和 `modes_TM` 与 CUDA 的 TM 求解器采用相同的因子分解选项，默认使用 Li 逆规则（`factorization=:li`）。也可选 `:strict` 或 `:direct_p`。快速版先在完整傅里叶基中恢复物理模态，再保留中心行。旧版的 `:direct_p` 算子可用显式参数选择，截断顺序统一使用新版。详见 [MKL 速度和精度对照](benchmarks/REPORT_MKL_TM.md)。

`modes_TE` 返回单位范数向量。`modes_TM` 按 vᵀPv=1 归一化，P 是逆介电常数的傅里叶卷积矩阵。运行 `julia --project=. test/mkl.jl` 验证 CPU 版，有 NVIDIA GPU 时可另运行 `julia --project=. test/mkl_cuda.jl` 交叉验证。

共享实现与整合前后的 MKL 和 CUDA 对照见[本机整合报告](benchmarks/REPORT_INTEGRATION.md)。

## Apple 独立环境

在 macOS 上从仓库根目录运行以下命令。可同时使用 `RCWA_Appl` 和 `RCWA_Metal` 前缀。Apple 环境使用 AppleAccelerate、Metal 和 ToeplitzMatrices，本轮批量扫描在 Apple M4 Pro、Julia 1.13.5 上验证。

```sh
julia --project=apple -e 'using Pkg; Pkg.instantiate()'
julia test/dynamic_loading.jl
julia --project=apple test/appl.jl
julia --project=apple test/full_wrappers.jl
julia --project=apple test/namespaces.jl
julia --project=apple --threads=4 test/metal.jl
julia --project=apple --threads=4 benchmarks/apple_compare.jl
julia --project=apple --threads=4 benchmarks/apple_precision.jl
julia --project=apple benchmarks/apple_modes.jl
```

不同 N、Nc 及扫描点数下的速度和精度见 [Appl Float32 精度报告](benchmarks/REPORT_APPLE_PRECISION.md)、[新旧版对照](benchmarks/apple_precision.csv) 和 [Metal 对照](benchmarks/apple_refined.csv)。[上一轮 Li 基准](benchmarks/REPORT_APPLE_LI.md) 保留了修正前的数据。

[rcwa_appl.jl](rcwa_appl.jl) 支持 Float32、Float64，参数类型应统一。配对扫描返回两个 Float64 矩阵，每列对应一个点。Float32 输入时特征分解和传播使用单精度。Appl 衍射效率计算在截断之前，利用原矩阵残差联合修正最低的至多 7 个模态。该修正不改变 N 和 Nc，也不能替代截断收敛检查。每次扫描内共享几何矩阵，TM 的 Cholesky 分解及二次式系数只计算一次，各任务独立复用求解缓冲区。用 `workers` 指定任务数，默认为 1。

为兼容历史 Apple 调用，AppleAccelerate 的 TM 单点省略关键字时保留旧算法（`:legacy`，直接乘积、先截断再还原场）。**批量 TM 默认采用 `:li`**。要与批量结果对照，单点请显式指定 `factorization=:li`。两种接口都支持 `:li`、`:strict` 和 `:direct_p`，这三种方式均先恢复物理场再截断，与 Metal 一致。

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
