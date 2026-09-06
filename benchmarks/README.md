CUDA 性能验证

在安装了 CUDA.jl、MKL 和 ToeplitzMatrices 的 Julia 环境中，从仓库根目录运行：

```powershell
julia --startup-file=no --history-file=no benchmarks/run.jl
```

需要允许 Julia 正常创建预编译子进程、写入缓存并运行 CUDA kernel。
本次实际使用 Julia 1.12.5、CUDA.jl 5.9.0、RTX 4070 和 MKL（4 线程）。
缓存写入 Windows 临时目录中的 `rcwa-perf-depot`，原有全局 Project/Manifest 未改动。

`results/baseline_original.jl` 是修改前暂存区代码的快照，对应 Git blob
`14ac3434e6990eaa0bc98773246d64443bdb7d3d`。
直接运行原始代码会触发禁止 GPU 标量索引的错误，因而不为它报告加速倍数。

基准包含四个版本：

| 版本 | 处理方式 |
|---|---|
| baseline | 原始代码加必要 GPU 兼容修复；保持原来的精度、对角乘法、重复特征分解和重复求解 |
| single | baseline 加第 2 项单精度修改 |
| scaled | single 加第 3 项按列缩放、复用 GPU q 向量 |
| optimized | 当前工作区中的完整第 1–4 项修改 |

必要兼容修复：所有版本采用与当前代码完全一致的 GPU `kx` 构造方式；
TE 的 `q` 上传 GPU；对角求解右端和截断求解矩阵物化为 GPU 矩阵。
第 1 项的数据驻留修复是可运行基线的前提，不声称测得其相对不能运行版本的加速比。

每组先预热各版本 5 次，再交错随机顺序运行各版本 21 次。
每次计时前执行非完整 GC 和 CUDA 同步；计时覆盖函数调用及结束同步，
包含函数内部 CPU 特征分解、传输、分配与 GPU 运算，不包含最终结果下载、参考计算和 JIT 预热。
CUDA 内存池保持开启。记录墙钟耗时的中位数及 p10/p90；加速比为 baseline 中位数除以该版本中位数。
阶段计时差异较小时，应结合波动范围判断，不将噪声解释为收益。

参数：`p=1, f=0.37, d=0.21, nr=1.65, ng=1.1, n1=1, n2=1.2, λ=0.71, θ=0.11 rad`。
`N=8,32,64,128`；fast 入口取 `Nc=N/2`。所有入口使用相同光学结构。
这不是完整参数域的精度认证或性能保证。

输出：

- `results/summary.csv`：全部阶段的耗时、加速比、精度差异和能量误差。
- `results/samples.csv`：所有原始计时样本。
- `results/environment.toml`、`results/versioninfo.txt`：环境、源码哈希和原始版本运行错误。
- `results/baseline.jl`、`single.jl`、`scaled.jl`、`optimized.jl`：本轮实际执行的代码快照。
- `results/initial_cpu_kx_baseline/`：第一轮探索性结果；其中 baseline 的 kx 在 CPU 构造，
  与最终 GPU 构造的舍入路径不同，不能用于严格的逐阶段精度归因。最终报告使用统一 GPU kx 的复测数据。

误差列含义：`max_abs_delta` 是该版本相对可运行 baseline 的 DR/DT 最大绝对差；
`fp64_max_abs_error` 是相对独立 Float64 CPU 参考的最大绝对差；
`energy_error` 是 `abs(sum(DR)+sum(DT)-1)`。
fast 方法存在模态截断近似，能量误差也包含该近似的影响。
