# 可选实验求解器

生产级 CUDA 求解器的用法与限制见 [CUDA 文档](../cuda/README.md)。Jacobi 与 IPT 的调度和验收位于 `cuda/`，共享计算内核位于 `common/`。原 `small_eigen.jl`、`cpu_scan.jl`、`te_scan.jl` 和 `tm_scan.jl` 仅用于兼容旧脚本。

按需启用 cuSOLVER syevdx 和 Davidson：

```julia
include("rcwa_CUDA.jl")
include("experimental/partial_eigen.jl")
using .PartialTEEigen
```

上述加载方式同时提供 `RCWA_CUDA.PartialTEEigen`。普通 MKL 和 CUDA 入口不会主动加载这些实验算法。
