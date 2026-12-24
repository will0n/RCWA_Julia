# RCWA_Julia · 单层一维光栅

用 Julia 的严格耦合波分析法（RCWA）计算各衍射级次的反射率和透射率。支持 TE、TM 单点计算和周期 × 深度扫描，可在 MKL、CUDA、AppleAccelerate 和 Metal 上运行。

[函数使用指南](USAGE.md) · [扫描示例](examples/littrow_te.jl) · [性能与精度](benchmarks/REPORT_EXTERNAL_RCWA.md) · [Mac 回归](benchmarks/REPORT_APPLE_PR6.md) · [独立求模](benchmarks/REPORT_APPLE_STANDALONE_MODES.md)

## 适合哪些问题？

**RCWA_Julia** 专注于单层一维矩形光栅。对各向同性介质，当入射波矢沿槽线的分量为零时，TE 和 TM 可以独立求解。扫描光栅深度时，同一周期的所有深度共享一次模态计算。100 × 100 的周期与深度网格只需求模 100 次。

**RigorousCoupledWaveAnalysis.jl** 支持多层结构和二维周期图形，适合需要通用矢量求解、层间场分布或吸收分析的任务。它的常用 ETM 接口返回总反射率和总透射率，RCWA_Julia 直接返回逐级效率，便于追踪目标衍射级次。

> 在 8 组单线程双精度 Littrow 算例中，本项目 MKL 相对 RigorousCoupledWaveAnalysis.jl 1.2.0 的 CPU ETM 加速 **7.96～21.42 倍**。总反射率和总透射率的最大绝对差为 **1.47 × 10⁻¹³**。TM 对照采用 `:strict`。[测试条件、截断误差与加速原因](benchmarks/REPORT_EXTERNAL_RCWA.md)

## 快速开始

在仓库根目录按平台选择一条命令启动 Julia。

| 平台 | 启动命令 | 可用后端 |
|---|---|---|
| x86-64，支持 MKL | `julia --project=. --threads=auto` | MKL、CUDA（需 NVIDIA GPU） |
| Apple 芯片 Mac | `julia --project=apple --threads=auto` | AppleAccelerate、Metal |

首次使用时在 Julia 中运行 `using Pkg; Pkg.instantiate()`。下面用 CPU 计算一级 Littrow 入射下的零级透射效率。

```julia
include(Sys.isapple() ? "rcwa_appl.jl" : "rcwa_MKL.jl")

p, λ, N = 600.0, 632.8, 15
θ = asin(λ / (2p))  # 入射侧折射率为 1
DR, DT = rcwa_TE(p, 0.5, 500.0, 1.457, 1.0, 1.0, 1.457, λ, θ, N)
println("零级透射效率 = ", 100 * DT[N+1], "%")
```

更多调用方式见[函数速查](USAGE.md#函数速查)、[GPU 与配对扫描](USAGE.md#单点与配对扫描)和[周期与深度网格](USAGE.md#周期与深度网格)。根环境中的第三方对照包要求 CUDA.jl 5.x，核心求解器的 CUDA.jl 6 测试方式见[安装与测试](USAGE.md#安装与测试)。

[基准测试](benchmarks/README.md) · [许可证](LICENSE)
