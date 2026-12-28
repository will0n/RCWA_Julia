# SimpleRCWA1D.jl · 单层一维光栅

用 Julia 的严格耦合波分析法（RCWA）计算各衍射级次的反射率和透射率。支持 TE、TM 单点计算和周期 × 深度扫描，可在 MKL、CUDA、AppleAccelerate 和 Metal 上运行。

[函数使用指南](USAGE.md) · [扫描示例](examples/littrow_te.jl) · [性能与精度](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_EXTERNAL_RCWA.md) · [Mac 回归](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_APPLE_PR6.md) · [独立求模](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_APPLE_STANDALONE_MODES.md)

## 与 RigorousCoupledWaveAnalysis.jl 的区别

如果目标是优化**单层一维矩形光栅**，跟踪指定衍射级次随周期、深度变化的效率，SimpleRCWA1D.jl 可以直接输出所需级次。若研究多层干涉、二维图形、吸收或层内电磁场，优先考虑 RigorousCoupledWaveAnalysis.jl 的通用矢量模型。

| 比较项 | SimpleRCWA1D.jl | RigorousCoupledWaveAnalysis.jl 1.2.0 |
|---|---|---|
| 结构与材料 | 单层一维二元矩形光栅，实数正折射率、各向同性 | 多层结构、二维周期图形、复介电常数和部分各向异性材料 |
| 入射与偏振 | 正入射或入射面垂直于槽线的斜入射，独立求 TE 或 TM | 可指定极角和方位角，联立横向场分量 |
| 求解方式 | 实对称本征问题，直接匹配单层两侧边界 | 增强传输矩阵（ETM）或散射矩阵（SRCWA）等 |
| 阶数控制 | 分别控制傅里叶基底、保留模态数和输出级次 | 对照使用的 ETM 接口由 `Nx, Ny` 指定傅里叶网格，未提供等价的 `Nc` 参数 |
| 常用输出 | 逐级反射率和透射率、本征模式的傅里叶系数 | `etm_reftra`、`srcwa_reftra` 返回总反射率和透射率，另有内部振幅、场和功率流接口 |

当沿槽线的波矢分量为零时，TE 与 TM 解耦。保留相同的 M 个傅里叶级次，本项目单偏振特征矩阵为 M×M，第三方矢量对照为 2M×2M。这一优势也适用于非 Littrow 的平面内斜入射。一般锥形入射可能产生偏振耦合，超出本项目适用范围。

> **同阶全谱对照**　8 组单线程双精度 Littrow 算例中，本项目 MKL 相对第三方 CPU ETM 加速 **7.96～21.42 倍**。TM 采用 `:strict`，没有额外截断本征模式。总反射率和总透射率最大绝对差为 **1.47 × 10⁻¹³**，该数字只衡量两种实现的总功率一致性。[测试条件与加速原因](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_EXTERNAL_RCWA.md)

## 本征模式截断如何影响结果？

`N` 决定傅里叶基底大小。减小 `Nc` 会同时减少参与边界匹配的模态和傅里叶级次，可能改变衍射效率。`orders` 只筛选输出。建议先用 `Nc=N` 检查 `N` 是否收敛，再分别为 TE 和 TM 选择 `Nc`。

<details>
<summary>展开查看独立求模与快速衍射的区别、截断误差和加速比</summary>

以 `N=40` 为例，傅里叶级次为 −40 到 +40。下列操作改变的计算量和保留的信息不同。

| 选择 | 计算规模 | 适用场景 |
|---|---|---|
| 全阶衍射 `Nc=N=40` | 81 个模态和 81 行傅里叶系数，边界系统为 162×162 | 建立同 N 的参考解，再增大 N 检查收敛 |
| 独立求模 `nmodes=7` | 取算子最低的 7 个本征值及对应向量，模态矩阵为 **81×7** | 分析少数模态，保留每个模态的完整傅里叶展开 |
| 快速衍射 `Nc=3` | 取前 7 个模态及中心 7 行，模态块为 **7×7**，边界系统缩至 14×14 | 加速参数扫描，但会改变界面匹配和衍射效率 |
| 网格 `orders=-2:2` | 只输出 5 个级次，不改变求模或边界方程 | 减少输出内存和设备下载量 |

**截断收益取决于偏振和目标精度。** 在周期 600 nm、深度 500 nm、填充率 0.5、波长 632.8 nm 的一级 Littrow 算例中，固定 N=40，比较本项目 MKL 单线程快速解与全阶解。差值取所有反射、透射级次的最大绝对差，缺失级次按零补齐。

| Nc | TE 加速 | TE 最大差 | TM Li 加速 | TM Li 最大差 |
|---:|---:|---:|---:|---:|
| 3 | 3.50× | 4.49×10⁻⁵ | 2.48× | 2.76×10⁻³ |
| 5 | 2.68× | 4.85×10⁻⁶ | 2.07× | 8.52×10⁻⁴ |
| 9 | 1.62× | 2.05×10⁻⁷ | 1.56× | 2.10×10⁻⁴ |

若目标是绝对差小于 10⁻⁴，表中 TE 在 Nc=3 已达标，TM Li 到 Nc=9 仍未达标。即使覆盖全部传播级次，倏逝模式仍会影响边界匹配。减小 Nc 也不一定节省时间，例如 GPU Jacobi 仍需旋转全谱。

建议先令 `Nc=N` 增大 N，再固定 N，分别对 TE 和 TM 检查多个 Nc 下目标级次的变化。误差可能非单调，能量守恒也不能代替逐级收敛检查。截断测试与上面的第三方对照使用不同基线和 TM 离散方式，加速比不能直接相乘。[截断原始数据](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/results_external_rcwa/truncation.csv) · [选阶实验](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/nc_calibration/README.md) · [石英光栅 GPU 耗时标定](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/nc_calibration/LATENCY.md)

</details>

## 批量扫描与限制

同一周期的不同深度共用一组本征模式。CPU 自动分配线程，GPU 自动分批，两者都不会自动选择 `Nc`。GPU 衍射计算使用 Float32，接近截止、折射率对比强或模态近简并时，建议用 Float64 复核。

[网格用法与并行设置](USAGE.md#周期与深度网格) · [MKL 与 CUDA 实测](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_WINDOWS_PR8.md) · [AppleAccelerate 与 Metal 实测](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_APPLE_PR8.md)

## 快速开始

使用 Julia 1.12，在目标环境中按仓库地址安装。下面用 CPU 计算一级 Littrow 入射下的零级透射效率。

```julia
using Pkg
Pkg.add(url="https://github.com/will0n/SimpleRCWA1D.jl.git")
using SimpleRCWA1D

p, λ, N = 600.0, 632.8, 15
θ = asin(λ / (2p))  # 入射侧折射率为 1
DR, DT = rcwa_TE(p, 0.5, 500.0, 1.457, 1.0, 1.0, 1.457, λ, θ, N)
println("零级透射效率 = ", 100 * DT[N+1], "%")
```

更多调用方式见[函数速查](USAGE.md#函数速查)、[GPU 与配对扫描](USAGE.md#单点与配对扫描)和[周期与深度网格](USAGE.md#周期与深度网格)。[可选后端与源码环境](USAGE.md#包安装与可选后端) · [离线标定 Nc](USAGE.md#离线标定-nc)。

[基准测试](benchmarks/README.md) · [许可证](LICENSE)
