# SimpleRCWA1D.jl 函数使用指南

[项目首页](README.md) · [加载后端](#加载后端与命名空间) · [独立求模](#独立求模) · [单点与配对扫描](#单点与配对扫描) · [周期与深度网格](#周期与深度网格) · [MKL](#cpu-版-mkl-求解器) · [AppleAccelerate 与 Metal](#apple-独立环境) · [安装与测试](#安装与测试)

## 包安装与可选后端

使用 Julia 1.12 或更新的兼容 1.x 版本，在独立项目中执行以下命令。包名为 `SimpleRCWA1D`。按 Git URL 安装不需要注册到 General。

```julia
using Pkg
Pkg.add(url="https://github.com/will0n/SimpleRCWA1D.jl.git")
using SimpleRCWA1D
R, T = rcwa_TE(600., 0.5, 500., 1.457, 1., 1., 1.457, 632.8, 0., 15)
```

可用 `rev="v1.2.1"` 固定已发布版本，或用 `Pkg.develop(path="/path/to/SimpleRCWA1D.jl")` 测试本地检出。运行 `Pkg.test("SimpleRCWA1D")` 验证基础 CPU 接口。

包直接导出 CPU 单点、网格、独立求模及辅助函数，使用当前 Julia BLAS。`using SimpleRCWA1D` 同时导出四个后端命名空间。安装并加载对应依赖后，可以直接用模块前缀调用，参数、默认值、返回形状和存储位置与原后端一致。

| 入口 | 安装 | 加载 |
|---|---|---|
| `backend(:cpu)` | 无额外依赖 | `using SimpleRCWA1D` |
| `RCWA_MKL` | `Pkg.add("MKL")` | `using MKL` |
| `RCWA_CUDA` | `Pkg.add(["MKL","CUDA"])` | `using MKL, CUDA` |
| `RCWA_Appl` | `Pkg.add("AppleAccelerate")` | `using AppleAccelerate` |
| `RCWA_Metal` | `Pkg.add(["AppleAccelerate","Metal"])` | `using AppleAccelerate, Metal` |

例如在 NVIDIA GPU 上运行以下代码。

```julia
using MKL, CUDA, SimpleRCWA1D
args = (604:4:620, 304:4:320, 0.3, 1.457, 1.0, 1.0, 1.457, 632.8, 15)
DR, DT = RCWA_CUDA.rcwa_TE_grid(args...; Nc=5, orders=-2:2, eigensolver=:jacobi)
@assert DT isa CuArray{Float32,3} && size(DT) == (5, 5, 5)
```

Mac 上加载 `using AppleAccelerate, Metal, SimpleRCWA1D`，调用 `RCWA_Metal.rcwa_TE_grid` 返回同形状的 `MtlArray`。两种 GPU 网格都保留设备数组，需要下载时显式调用 `Array(DT)`。缺少扩展时直接调用会报错，不会自动改用 CPU。原有 `backend(:mkl)`、`backend(:cuda)`、`backend(:apple)`、`backend(:metal)` 仍返回底层实现模块，可继续使用。MKL 和 AppleAccelerate 会影响当前进程的 BLAS 配置。

Mac 包入口示例（在已安装三个包的新会话中运行）：

```julia
using AppleAccelerate, Metal, SimpleRCWA1D
args = (604:4:620, 304:4:320, 0.3, 1.457, 1.0, 1.0, 1.457, 632.8, 15)
r, t = RCWA_Appl.rcwa_TE_grid(args...; Nc=5, orders=-2:2)
R, T = RCWA_Metal.rcwa_TE_grid(args...; Nc=5, orders=-2:2, eigensolver=:jacobi)
@assert t isa Array{Float64,3} && T isa MtlArray{Float32,3}
@assert size(t) == size(T) == (5,5,5)
```

也可先加载 SimpleRCWA1D，再加载 AppleAccelerate 和 Metal。固定命名空间与 `backend(:apple)`、`backend(:metal)` 指向相同求解逻辑。Metal 网格的自动分批用 `batch_size=:auto`，网格求模请选 `:cpu`、`:jacobi` 或 TE 的 `:ipt`。Metal 独立求模的 `:cpu` 和 `:auto` 返回主机数组。

若 Julia 1.13 在 FFTW 1.9.0 的 providers.jl 预编译时报 `ccall library name` 错误，先检查 General 注册表更新是否成功。在临时测试环境刷新注册表并重新解析依赖。本次 Mac 测试使用 FFTW 1.10.0 通过。详见 [Apple 包化验证](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_APPLE_PACKAGE.md)。

**原有脚本用户**请从仓库根目录启动 `julia --project=windows --threads=auto` 或 `julia --project=apple --threads=auto`，首次运行 `using Pkg; Pkg.instantiate()`。原先的 Windows 对照依赖已迁入 `windows/Project.toml`。下文的 `include` 示例与离线实验使用源码环境，路径均相对于仓库根目录。建议与包入口分开会话，避免同名函数冲突。

## 函数速查

表中用 `TE` 举例，将函数名中的 `TE` 换为 `TM` 即可计算另一种偏振。

| 任务 | 入口 | 返回结果 |
|---|---|---|
| 单点全阶 | `rcwa_TE(p,f,d,nr,ng,n1,n2,λ,θ,N)` | 反射、透射效率向量，级次为 `-N:N` |
| 单点截断 | `fast_rcwa_TE(p,f,d,nr,ng,n1,n2,λ,θ,N,Nc)` | 两个长度为 `2Nc+1` 的向量 |
| 波长与角度逐点配对 | `fast_rcwa_TE(p,f,d,nr,ng,n1,n2,waves,angles,N,Nc)` | 两个矩阵，每列对应一对波长与角度。支持 CUDA、AppleAccelerate 和 Metal |
| 周期和深度的所有组合 | `rcwa_TE_grid(periods,depths,f,nr,ng,n1,n2,λ,N; kwargs...)` | 两个三维数组，轴依次为周期、深度、输出级次 |
| 单独计算模态 | `modes_TE(p,f,nr,ng,n1,n2,λ,θ,lo,hi; nmodes=k)` | 返回传播常数 q 和完整傅里叶行的模态矩阵 W |

`p`、`d`、`λ` 分别是周期、深度和真空波长，使用同一长度单位。`f` 为脊的填充率，`nr` 和 `ng` 为脊、槽折射率，`n1` 和 `n2` 为入射侧、出射侧折射率。`θ` 使用弧度。效率以比例返回，乘以 100 可转为百分数。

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

`cpu/` 存放 CPU 标量求解、模态和网格，`cuda/` 存放 TE、TM、传播、Jacobi 与 IPT，`apple/` 存放 Apple 专用实现。`common/` 存放全阶入口、几何、网格与共享内核。`experimental/` 只保留可选实验求解器和旧路径兼容入口。见[重构前后验证](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_LAYOUT.md)。

## 独立求模

用 `modes_TE` 或 `modes_TM` 分析光栅层本身。无需输入深度。为兼容旧调用保留出射侧折射率 `n2`，它不参与层内求模。以下例子使用 MKL 和 CUDA，物理参数在同一次调用中需保持相同浮点类型。

```julia
include("rcwa_MKL.jl")
include("rcwa_CUDA.jl")
p, λ = 600.0, 632.8
a = (p, 0.5, 1.457, 1.0, 1.0, 1.457, λ, asin(λ/(2p)))
q, W = RCWA_MKL.modes_TE(a..., -40, 40)  # 旧调用保留全部 81 列
qt, V = RCWA_MKL.modes_TE(a..., -40, 40; nmodes=7, eigensolver=:ipt)
qm, U = RCWA_MKL.modes_TM(a..., -40, 40; nmodes=7, factorization=:li)
ag = Float32.(a)
qg, Wg = RCWA_CUDA.modes_TE(ag..., -40, 40; nmodes=7, eigensolver=:auto)
qh, Wh = RCWA_CUDA.modes_TM(ag..., -40, 40; nmodes=7, eigensolver=:jacobi)
@assert size(Wg) == size(Wh) == (81,7)
first_mode = Array(Wg)[:,1]  # 整批下载后再用 CPU 索引
```

**如何读结果**　`lo:hi` 是实际傅里叶级次范围，可不对称。设 `m=hi-lo+1`，默认 `nmodes=m`，可选任意整数 `1 ≤ k ≤ m`。按算子特征值 μ 从小到大取前 k 个，`q[j]=sqrt(complex(-μ[j]))`，`W[i,j]` 对应第 j 个模态在级次 `lo+i-1` 上的系数。列的符号不唯一，简并模态应比较子空间。

**归一化**　TE 列满足欧氏单位范数。TM 列满足 `v'Pv=1`，P 为逆介电常数卷积矩阵。Li 模态按 P 正交，`:strict`、`:direct_p` 的不同列按介电常数卷积矩阵 E 的逆正交。检查原始本征方程时使用 `A*W + W*Diagonal(q.^2)`。

| 独立求模 | 默认与可选求解器 | 返回位置 |
|---|---|---|
| MKL | `:cpu` 和 `:auto` 均走 MKL。TE 可选 CPU `:ipt`，未通过验收回退 MKL | CPU |
| CUDA | 默认 `:cpu`，可选 `:auto`、`:jacobi`，TE 另有 `:ipt` | 两个结果都是 CuArray，含 CPU 求模路径 |
| AppleAccelerate | 默认 `:cpu` 和 `:auto` 使用 Accelerate。TE 可选自适应 CPU `:ipt`，未通过验收时直接求解 | CPU |
| Metal | 默认 `:cpu` 和 `:auto` 使用 Accelerate。TE/TM 可显式选 `:jacobi`，TE 另有 `:ipt` | 前两者为 CPU 数组，显式 GPU 路径返回两个 MtlArray |

四个后端的独立 TM 均默认 `:li`，也接受 `:strict`、`:direct_p`。CUDA 在主机用 Float64 组装算子，默认用 MKL 求模再上传，输出与输入精度一致。显式 GPU 求模要求 Float32 且 m≤81。Jacobi 支持任意 k，求全谱后选列。IPT 要求 m 为 5 至 81 的奇数，1≤k≤19，独立求模的偶数 k 会多求一列再裁剪（底层 ipt 仍要求奇数），拒绝时回退 GPU Jacobi。`:auto` 对 Float64 或 m>81 选择 MKL，对其余偶数 m 或偶数 k 选择 Jacobi，奇数时按下文 CUDA 策略取等效 `N=(m-1)÷2`、`Nc=(k-1)÷2`。详见[独立模态基准](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_STANDALONE_MODES.md)及 [Windows 最终回归](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_WINDOWS_PR7.md)。独立求模要求所有输入为有限值；弱对比近简并情形使用 MKL `:direct_p` 时建议用 Float64 并核对原始方程残差。

### Apple 独立求模示例

```julia
include("rcwa_appl.jl")
include("rcwa_metal.jl")
a = (600., .5, 1.457, 1., 1., 1.457, 632.8, asin(632.8/1200))
q, W = RCWA_Appl.modes_TE(a..., Int32(-40), Int32(40); nmodes=7, eigensolver=:ipt)
q0, W0 = RCWA_Metal.modes_TM(a..., -40, 40; factorization=:strict)
qg, Wg, flags, stats = RCWA_Metal.modes_TE(Float32.(a)..., -40, 40;
    nmodes=7, eigensolver=:ipt, adaptive=true, return_status=true, return_stats=true)
@assert size(qg) == (7,) && size(Wg) == (81,7)
@assert size(W0) == (81,81)
```

**迁移旧代码**　Apple 的独立 `modes_TM` 原默认 `:strict`，现在须显式传入该参数复现。衍射和网格接口默认值保持原样。四后端均保留位置参数，末两项为整数上下界，默认 `eigensolver=:cpu`。对输入精度 T，q 为 Complex{T}，W 为实数 T。Apple 主机求模支持 Float32、Float64，内部以 Float64 求解，再转换到输出精度。

Metal 在主机以 Float64 组装算子。显式 GPU 只接受 Float32、m≤81，Jacobi 旋转全谱并保留 k 列。TE IPT 要求 m 为 5 至 81 的奇数且 k≤19，偶数 k 多求一列再裁剪。越界会报错，Float64 或更大问题可用 `:cpu` 或 `:auto`。单个小矩阵的 GPU 调度成本较高，当前自动策略保留主机路径。需要设备输出时显式指定 GPU 求解器。

仅 Metal 独立 TE IPT 支持以上诊断参数。默认启用自适应预对角化，`adaptive=false` 可对照固定五阶预处理。`return_status=true` 在结果末尾追加单元素状态向量（0 表示接受，1 表示由 GPU Jacobi 重算），`return_stats=true` 追加含 `reasons` 与 `counts` 的统计。两项均默认关闭。详见 [Apple 实测](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_APPLE_STANDALONE_MODES.md)。

### 扫描模态与结果复用

`nmodes` 只减少列数。快速衍射入口的 `Nc` 还会裁剪傅里叶行。独立求模返回的 `(q,W)` 不能直接传给 `fast_rcwa_TE(...; modes=...)`。后者需要算子特征值和匹配的中心行。以下示例在固定波长、角度、周期和材料时复用模态，只改变深度。

```julia
include("rcwa_CUDA.jl")
p,f,nr,ng,n1,n2 = 600f0,.5f0,1.457f0,1f0,1f0,1.457f0
waves,angles = Float32[630,632.8],Float32[.1,.2]
A = RCWA_CUDA.te_scan_matrices(p,f,nr,ng,n1,waves,angles,40)
μ,V = RCWA_CUDA.te_scan_modes(A,3; backend=:auto)
for d in (300f0,500f0)
    R,T = RCWA_CUDA.fast_rcwa_TE(p,f,d,nr,ng,n1,n2,waves,angles,40,3; modes=(μ,V))
end
μtm,Wtm,EW = RCWA_CUDA.tm_scan_modes(p,f,nr,ng,n1,waves,angles,40,3;
                                    backend=:jacobi, factorization=:li)
```

这里 μ 的尺寸为 7×2，V、Wtm 和 EW 为 7×7×2。EW 用于构造 TM 的第二个场分量。多个周期和深度的组合优先使用下文网格入口。低层接口和 IPT 回退统计见 [CUDA 说明](cuda/README.md)。

### 模态系数相关与辅助函数

MKL、AppleAccelerate 和 Metal 模块导出的 `xcorr_centered(x,y,lo,hi)` 计算零填充互相关，返回滞后量 `lo:hi` 对应的值。两个输入必须是长度均为 `hi-lo+1` 的同类型 CPU 向量。例如对上面的 `W` 调用 `RCWA_MKL.xcorr_centered(W[:,1],W[:,2],-40,40)`。设备数据请先用 `Array` 下载。互相关没有 TM 的 P 权重，不能用它直接判断 TM 正交性。

若已有配对扫描的 μ 和 V，可用 `RCWA_CUDA.propagate_te_scan(p,f,d,nr,ng,n1,n2,waves,angles,40,3,μ,V)` 跳过求模。只有深度变化时才直接复用本例数据。低层 `fast_rcwa_TE_scan`、`fast_rcwa_TM_scan` 采用和配对入口相同的位置参数，求解器关键字为 `backend`。

## 单点与配对扫描

以下示例假设在新会话中单独加载对应入口。首个示例使用 CUDA。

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

选阶时先用 `Nc=N` 检查目标衍射级次随 `N` 是否收敛，再固定 `N` 评估减小 `Nc` 的速度收益和效率偏差。只需要少数输出级次时，网格接口可用 `orders` 筛选输出，保留全阶边界求解。见[阶数截断对精度和耗时的影响](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_EXTERNAL_RCWA.md#阶数截断对精度和耗时的影响)。

四个后端共用[全阶入口](common/full_order.jl)。`rcwa_TE(args..., N; kwargs...)` 等价于 `fast_rcwa_TE(args..., N, N; kwargs...)`，TM 同理。参数类型、可用关键字及默认值由对应的快速入口决定。全阶 TE 选择 GPU IPT 时仍需满足 `2 ≤ N ≤ 9`，不会自动降低阶数。

### MKL 和 CUDA 单点选项

单点特征求解默认仍使用 MKL。MKL 后端的 TE 可显式选择 CPU IPT，适用于只保留少数模态的计算。它会预对角化中心子块，再迭代求低阶模态。全阶、小矩阵、未收敛或未通过残差、正交性和低阶谱检查时使用 MKL 直接求解。回退会有额外开销。

CUDA 单点 TE 和 TM 的 `boundary=:auto` 在 `Nc ≤ 15` 时复用二维扫描的共享内存边界内核。更高阶自动使用 cuBLAS。可用 `boundary=:cublas` 对照原路径，或在支持范围内指定 `:tiled`。此选项仅用于标量输入。详见[单点实测](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_SINGLE_POINT.md)。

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

IPT 未通过验收的点仍由 GPU Jacobi 重算。自动策略根据级次选择，不在运行时测速。TM 默认仍为 `:li`。特征求解选项与单点边界选项 `boundary=:auto` 相互独立。见 [TE/TM 网格实测](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_CUDA_AUTO_GRID.md)。

特征求解默认使用 MKL（`:cpu`）。批量计算可设置 `workers` 并使用 Julia 多线程。TE 可选择 `eigensolver=:ipt` 或 `:jacobi`，TM 可选择 `:jacobi`，GPU Jacobi 支持 N ≤ 40。TM 默认使用 Li 逆规则（`factorization=:li`），可用 `:strict` 对照旧版离散，或用 `:direct_p` 比较直接乘积。

物理参数使用 Float32，级次使用整数。TE 的 IPT 适用于 2 ≤ N ≤ 40 且 Nc ≤ min(9,N)，未通过验收的点自动回退到 GPU Jacobi。当前实现面向实数正折射率。高对比材料和截止附近应检查 N、Nc 的收敛性。更多接口见[求解器说明](cuda/README.md)。

## 周期与深度网格

四个入口文件 `rcwa_MKL.jl`、`rcwa_appl.jl`、`rcwa_CUDA.jl`、`rcwa_metal.jl` 都提供 `rcwa_TE_grid` 和 `rcwa_TM_grid`。可通过各自的命名空间调用。

```julia
include("rcwa_MKL.jl")  # 或选择另一个后端
using LinearAlgebra
BLAS.set_num_threads(1)  # 可选，限制当前进程的 BLAS 内层线程
periods, depths = 604:4:1000, 304:4:700
args = (periods, depths, 0.3, 1.457, 1.0, 1.0, 1.457, 632.8, 15)
opts = (; incidence=:littrow, orders=-2:2)  # CPU 默认自动按周期并行
DR, DT = rcwa_TE_grid(args...; opts...)
DRtm, DTtm = rcwa_TM_grid(args...; opts..., factorization=:li)
# 如已安装 Plots
# using Plots
# contourf(depths, periods, 100 .* Array(@view DT[:,:,3]), xlabel="Depth (nm)", ylabel="Period (nm)")
```

- 两个轴取笛卡尔积。输出为 `(length(periods), length(depths), length(orders))`，级次顺序与 `orders` 一致。CPU 返回 Float64 数组，CUDA 和 Metal 返回设备上的 Float32 数组。
- `incidence=:littrow` 为正角一级 Littrow，θ=asin(λ/(2n₁p))。也可传固定弧度值或与周期一一对应的角度向量。
- 默认 `Nc=N`，保留全阶模态。`orders` 仅筛选输出，默认取 `-Nc:Nc`。若设置小于 N 的 Nc，应检查截断收敛。TM 网格在四个后端统一默认 `:li`，支持 `:strict` 和 `:direct_p`。
- MKL、AppleAccelerate 网格默认 `workers=:auto`。CUDA 和 Metal 网格仍默认 `workers=1`，此时 `workers` 控制主机求模的任务数。四个后端网格默认 `eigensolver=:cpu`。GPU 后端可用 `:jacobi`（N ≤ 40），TE 还支持 `:ipt`（2 ≤ N ≤ 40，Nc ≤ 9）。CUDA 可选 `eigensolver=:auto`。CPU 按周期分配任务，不使用传播批大小。

[调用示例](examples/littrow_te.jl) · [本机速度及精度报告](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_GRID.md)。Windows 运行 `julia --project=windows --threads=auto test/grid.jl`；macOS 运行 `julia --project=apple --threads=auto test/grid.jl`。

在上例的 `opts` 基础上增加 `Nc`，即可采用与 `fast_rcwa_TE`、`fast_rcwa_TM` 相同的模态截断顺序。下面从 31 阶本征问题中保留 11 个模态用于边界匹配，仍然只输出 5 个级次。请用全阶结果检查截断误差。

```julia
fastopts = (; opts..., Nc=5)
DR5, DT5 = rcwa_TE_grid(args...; fastopts...)
DRtm5, DTtm5 = rcwa_TM_grid(args...; fastopts..., factorization=:li)
```

Mac 上的 100×100 对照可运行 `julia --project=apple --threads=auto benchmarks/apple_grid.jl`。详见[基准说明](benchmarks/README.md)和 [PR #6 的 Apple 回归报告](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_APPLE_PR6.md)。

### CPU 网格自动并行

从仓库根目录运行 `julia --project=windows --threads=auto`，Mac 使用 `julia --project=apple --threads=auto`。用 `Threads.nthreads(:default)` 查看当前会话可用的默认线程池大小。只有一个线程时需重新启动 Julia 才能扩充线程池。

```julia
include("rcwa_MKL.jl")  # Mac 改为 rcwa_appl.jl
periods, depths = 604:0.1:1000, 304:0.1:700
args = (periods, depths, 0.3, 1.457, 1.0, 1.0, 1.457, 632.8, 40)
opts = (; incidence=:littrow, Nc=3, orders=-2:2, workers=:auto)
DR, DT = rcwa_TE_grid(args...; opts...)
# TM 使用 rcwa_TM_grid(args...; opts..., factorization=:li)
```

- 省略 `workers` 与指定 `:auto` 等价。按周期数、深度数、N 和 Nc 估计工作量，任务数不超过周期数与默认线程池大小。单周期或很小的网格走串行路径。每个周期只求模一次，深度循环复用该任务的边界和 LU 缓冲区。
- 显式指定 `workers=1` 可恢复单任务行为，适合已在外层并行的调用。也可传不超过默认线程池大小的正整数。该默认值仅适用于 CPU 二维网格，不改变配对扫描。CPU 不使用 `batch_size`。
- 网格函数不会改写进程的 BLAS 线程设置。多个 Julia 任务同时做大矩阵求解时，可在脚本入口尝试 `BLAS.set_num_threads(1)`，避免嵌套并行。该设置影响同一进程中的其他 BLAS 调用。
- 3961×3961、五级输出的 DR 和 DT 合计约 1.17 GiB，尚未计入求模工作区。如果只看零级，使用 `orders=0:0`，从 `DT[:,:,1]` 取值。基准测试应预热，避免在内存紧张时反复保留大数组。参见[完整网格实测](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_CPU_GRID3961.md)。

### CUDA 与 Metal 自动分批

`Nc` 仍须是 `0:N` 范围内的整数，省略时为 N。`Nc=:auto`、`nc_tol` 等尚未开放。[离线标定](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/nc_calibration/LATENCY.md)中的查找表只针对指定材料和网格，不会被求解器自动加载。

CUDA 和 Metal 网格省略 `batch_size` 或传 `:auto` 时，根据网格点数与每个系统的工作区大小确定每批上限。传正整数（如 `1024`）仍会固定上限。这个选项与 `eigensolver` 独立。Metal 网格的求模选项为 `:cpu`、`:jacobi` 和仅 TE 的 `:ipt`，不接受 `eigensolver=:auto`。

CUDA 的 TE 和 TM 在 `0 ≤ Nc ≤ 15` 时用共享内存求解边界系统，超过范围使用 cuBLAS。自动分批以约 16 MiB 的可复用传播缓冲区为目标，不含全部输出、模态、状态和库内部工作区。它不查询实时空闲显存。显存紧张时可手动减小批大小；若完整输出仍放不下，应分段扫描深度或减少 `orders`。详见 [397×397 实测](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_GRID397.md)。

Metal 的 TE 网格在 N=40 且显式选 `eigensolver=:ipt` 时使用自适应子块预对角化，支持 Nc=0～9。验收失败的周期在设备上用 Jacobi 重算。其他 N 的网格以及单点、配对扫描保持原有 IPT 策略。

Metal 在 `0 ≤ Nc ≤ 15` 时用线程组共享内存求解边界系统，每批最多 8192 点。Nc 更大时使用设备内存，每批最多 1024 点，同时按每点增广矩阵和传播缓冲区大小将目标工作区限制在 64 MiB 左右，至少一组。手动设置正整数会覆盖这两个上限。每批实际点数不会超过剩余点数。统一内存还要容纳整张网格的输出、状态、模态和主机副本。内存不足时可减小批大小、减少输出级次或分段计算深度。参见 [Apple 网格实测](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_APPLE_PR8.md)。

在 Mac 上用 `julia --project=apple --threads=auto` 启动。以下示例在两个模块中保持相同的 Nc，显示周期为横轴、深度为纵轴的零级透射率。绘图需要另备 Plots，计算不依赖它。

```julia
include("rcwa_appl.jl")
include("rcwa_metal.jl")
ps, ds = 604:1000, 304:700
a = (ps, ds, .3, 1.457, 1., 1., 1.457, 632.8, 40)
kw = (; Nc=3, incidence=:littrow, orders=-2:2)
rc, tc = RCWA_Appl.rcwa_TE_grid(a...; kw..., workers=:auto)
rg, tg = RCWA_Metal.rcwa_TE_grid(a...; kw..., eigensolver=:jacobi, batch_size=:auto)
r, t = Array(rg), Array(tg)
@assert size(t) == size(tc) == (397,397,5)
using Plots
heatmap(ps, ds, transpose(t[:,:,3]); xlabel="Period (nm)", ylabel="Depth (nm)")
```

### GPU 数组绘图与批量下载

CUDA 和 Metal 网格返回设备数组。绘图库可能逐元素读取输入来计算极值，导致大量同步或触发标量索引错误。先选取所需级次并一次性复制到主机，再调用绘图库。以下示例需要 Plots。

```julia
using CUDA, Plots
include("rcwa_CUDA.jl")
CUDA.allowscalar(false)  # 及早发现意外的逐元素设备访问
periods, depths = 604:1000, 304:700
args = (periods, depths, 0.3, 1.457, 1.0, 1.0, 1.457, 632.8, 40)
orders = -2:2
opts = (; incidence=:littrow, Nc=3, orders, eigensolver=:auto, batch_size=:auto)
DR, DT = RCWA_CUDA.rcwa_TE_grid(args...; opts...)
i0 = only(findall(==(0), orders))  # 此例中第三个切片才是零级
T0 = Array(@view DT[:, :, i0]) .* 100
contourf(depths, periods, T0, xlabel="Depth (nm)", ylabel="Period (nm)",
         colorbar_title="T0 (%)", levels=20)
```

- 只画零级时可直接传 `orders=0:0`，此时读取 `DT[:,:,1]`。不必为减少输出而改变 `Nc`。
- 要反复分析多个级次时，先用 `R, T = Array(DR), Array(DT)` 各批量下载一次，再在 CPU 上切片。Metal 的 MtlArray 也可使用 `Array`。避免在循环里逐点读取或反复下载整个数组。
- 不建议用 `CUDA.@allowscalar` 包住绘图来隐藏问题。计时前先预热，CUDA 计算用 `CUDA.@sync` 包住调用，另行测量下载和绘图，避免把首次编译和渲染算入求解时间。

## 离线标定 Nc

[石英与空气标定实测](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_OFFLINE_NC.md)。验证网格边长至少 16，需覆盖所有周期段。适用于固定材料、占空比和波长的正一级 Littrow 周期 × 深度扫描。第一步只加载 MKL，第二步需要 NVIDIA GPU 和 CUDA.jl。生产求解器仍接收整数 `Nc`，不会读取标定文件。

```julia
include("tools/calibrate_Nc.jl")
using .NCCalibration, LinearAlgebra
BLAS.set_num_threads(1)  # 独立标定进程中避免嵌套并行

physical = calibrate_Nc(;
    periods=(604.0, 1000.0), depths=(304.0, 700.0),
    nr=1.457, ng=1.0, n1=1.0, n2=1.457, λ=632.8, f=0.3,
    N=40, orders=-2:2, polarization=(:TE, :TM),
    mode=:standard, tol=1e-4, safety=0.9, seed=92173)
save_calibration("silica_physical.toml", physical)

include("tools/calibrate_cuda.jl")
using .NCCUDA
model = tune_cuda(load_calibration("silica_physical.toml"); validation_side=397)
save_calibration("silica_cuda.toml", model)
for pol in (:TE, :TM)
    result = model["results"][string(pol)]
    if result["validated"]
        @show pol predict_Nc(model, pol, 800.0, 500.0)
    else
        @warn "标定未通过" pol result["reason"]
    end
end
```

| mode | MKL 训练网格 | CUDA 选阶网格 | 每方案计时轮数 |
|---|---:|---:|---:|
| `:quick` | 16×16 | 64×64 | 3 |
| `:standard` | 32×32 | 192×192 | 5 |
| `:strict` | 64×64 | 397×397 | 9 |

- `periods`、`depths` 各传两个递增端点。支持 `2 ≤ N ≤ 40`，单偏振可传 `polarization=:TE` 或 `:TM`。TM 固定使用 Li 因子分解。`:strict` 只增加采样和计时密度。示例列出了可选参数的默认值。
- 物理阶段用同一 `N` 的 MKL Float64 全阶解作参考，比较指定级次和所有可能传播级次的 DR、DT 最大绝对差。周期划为 1、4、8 或 16 个等宽区间，同一区间所有深度共用一个阶数。训练与设备筛选要求误差不超过 `tol*safety`。CUDA 使用 Float32、自动求模和自动分批，按同步耗时中位数选阶，最快值 3% 以内优先简化分组。
- 两步都返回主机端字典。换 GPU 时可重新加载物理表并运行 `tune_cuda`。换材料、波长、几何范围、偏振、精度要求或 `N` 时重新标定。配置保存在 `model["config"]`，应在使用前核对。文件同名会覆盖。
- 选阶后在独立随机网格按 `tol` 验收，结果见 `result["holdout"][1]`（存在可行候选时）。`predict_Nc` 对超出范围、未标定或未通过验收的请求报错。单点返回的整数仅适用对应周期段，不要直接用于跨段网格。验证通过不保证连续域达标或 `N` 已收敛。

## CPU 版 MKL 求解器

[rcwa_MKL.jl](rcwa_MKL.jl) 可在不使用 GPU 的环境中独立运行。与 CUDA 同时加载时使用 `RCWA_MKL` 前缀。物理参数应统一使用 Float32 或 Float64，衍射效率返回 Float64 向量。

```julia
include("rcwa_MKL.jl")
args = (1.0, .37, .21, 1.65, 1.1, 1.0, 1.2, .71, .11)
r, t = fast_rcwa_TM(args..., 40, 5)
q, W = modes_TM(1.0, .37, 1.65, 1.1, 1.0, 1.2, .71, .11, -40, 40)
```

MKL 的 `rcwa_TM`、`fast_rcwa_TM` 和 `modes_TM` 与 CUDA 的 TM 求解器采用相同的因子分解选项，默认使用 Li 逆规则（`factorization=:li`）。也可选 `:strict` 或 `:direct_p`。快速版先在完整傅里叶基中恢复物理模态，再保留中心行。旧版的 `:direct_p` 算子可用显式参数选择，截断顺序统一使用新版。详见 [MKL 速度和精度对照](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_MKL_TM.md)。

`modes_TE` 返回单位范数向量。`modes_TM` 按 vᵀPv=1 归一化，P 是逆介电常数的傅里叶卷积矩阵。运行 `julia --project=windows test/mkl.jl` 验证 CPU 版，有 NVIDIA GPU 时可另运行 `julia --project=windows test/mkl_cuda.jl` 交叉验证。

共享实现与整合前后的 MKL 和 CUDA 对照见[本机整合报告](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_INTEGRATION.md)。

## Apple 独立环境

在 macOS 上从仓库根目录运行以下命令。可同时使用 `RCWA_Appl` 和 `RCWA_Metal` 前缀。Apple 环境使用 AppleAccelerate、Metal 和 ToeplitzMatrices，本轮批量扫描在 Apple M4 Pro、Julia 1.13.5 上验证。

```sh
julia --project=apple -e 'using Pkg; Pkg.instantiate()'
julia test/dynamic_loading.jl
julia --project=apple test/appl.jl
julia --project=apple --threads=auto test/cpu_grid_workers.jl
julia --project=apple --threads=auto test/metal_grid_boundary.jl
julia --project=apple test/apple_standalone_modes.jl
julia --project=apple --threads=4 test/grid.jl
julia --project=apple test/full_wrappers.jl
julia --project=apple test/namespaces.jl
julia --project=apple --threads=4 test/metal.jl



```

不同 N、Nc 及扫描点数下的速度和精度见 [Appl Float32 精度报告](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_APPLE_PRECISION.md)、[新旧版对照](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/apple_precision.csv) 和 [Metal 对照](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/apple_refined.csv)。[上一轮 Li 基准](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_APPLE_LI.md) 保留了修正前的数据。

[rcwa_appl.jl](rcwa_appl.jl) 支持 Float32、Float64，参数类型应统一。配对扫描返回两个 Float64 矩阵，每列对应一个点。衍射入口的 Float32 输入使用单精度特征分解和传播。Appl 衍射效率计算在截断之前，利用原矩阵残差联合修正最低的至多 7 个模态。该修正不改变 N 和 Nc，也不能替代截断收敛检查。每次扫描内共享几何矩阵，TM 的 Cholesky 分解及二次式系数只计算一次，各任务独立复用求解缓冲区。用 `workers` 指定任务数，默认为 1。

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

## 安装与测试

核心求解器的 CUDA.jl 兼容范围为 `[5.11, 6.0)` 和 `[6.3, 7.0)`。Windows 脚本环境为[第三方对照测试](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_EXTERNAL_RCWA.md)引入 RigorousCoupledWaveAnalysis 1.2.0，该版本要求 CUDA.jl 5，因此完整 Windows 脚本环境目前使用 5.x。双版本回归固定测试 **5.11.3** 与 **6.3.1**，仅在 6.3.1 的临时项目中移除此对照依赖。默认特征求解器仍为 MKL（`:cpu`）。

在有可用 NVIDIA GPU 的机器上运行以下命令。脚本为每个版本复制 windows/Project.toml 到独立临时目录并启动新进程，核对实际加载的版本和 cuBLAS 命名空间，测试自动选择、单点、TM、IPT、批量传播和二维网格。首次使用可能需要下载依赖。脚本不改写原项目或用户环境的依赖文件。

```powershell
julia --startup-file=no --project=windows test/cuda_versions.jl
```

另见[两版本单点及网格性能对照](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_CUDA_VERSIONS.md)。

Windows 脚本环境使用 Julia 1.12 和支持 MKL 的 x86-64 平台，CUDA 路径另需支持 CUDA 的 NVIDIA GPU。在仓库根目录运行

```powershell
julia --project=windows -e "using Pkg; Pkg.instantiate()"
julia --project=windows --threads=16 test/scan_eigen.jl
julia --project=windows test/partial_eigen.jl
julia --project=windows test/ipt.jl
julia --project=windows test/propagation.jl
julia --project=windows test/tm.jl
julia --project=windows test/full_wrappers.jl
julia --project=windows test/single_point.jl
julia --project=windows test/standalone_modes.jl
julia --project=windows test/cuda_auto.jl
julia --project=windows test/cuda_grid_boundary.jl
julia --project=windows --threads=auto test/cpu_grid_workers.jl
julia --project=windows test/namespaces.jl
```

以上 GPU 测试需要可用的 CUDA 设备。独立 MKL 测试见上文。Apple 芯片请使用上方的 [Apple 独立环境](#apple-独立环境)。其他专项实验的运行方式见 [基准说明](benchmarks/README.md)。

## 历史脚本与报告

原 `master` 分支的 Float64 CUDA 脚本保存在 [legacy/rcwa_CUDA.jl](legacy/rcwa_CUDA.jl)。该脚本的 TE 模态按 `abs(q)*norm(v)=1` 缩放。新 CUDA 独立求模采用与 MKL 一致的单位范数。需要复现旧缩放或旧 Float64 衍射入口时使用历史脚本。

性能与精度数据见 [TM 报告](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_TM.md)、[TE 扫描报告](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_SCAN_EIGEN.md)、[IPT 报告](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_IPT.md)和[传播报告](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_PROPAGATION.md)。历史测量对应报告记录的版本与默认设置。

许可证见 [LICENSE](LICENSE)。
