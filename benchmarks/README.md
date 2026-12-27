RCWA 性能验证

## Windows 与 CUDA 基准环境

从仓库根目录运行下列命令。Windows 基准环境位于 `windows/Project.toml`，可单独安装基准对照所需的依赖。

```sh
julia --project=windows -e 'using Pkg; Pkg.instantiate()'
julia --project=windows --threads=auto test/mkl.jl
julia --project=windows --threads=16 test/grid.jl
```

CUDA 双版本兼容性测试会从该项目创建临时环境，不修改现有环境。

```sh
julia --startup-file=no test/cuda_versions.jl
```

## MKL 和 CUDA 单点计算

[单点报告及复现步骤](REPORT_SINGLE_POINT.md)对比 v1.1.0 与 CPU IPT、CUDA 共享内存边界求解，包含斜入射和 Littrow 算例。

## Mac 周期与深度网格

[Apple M4 Pro 实测、四后端比较和架构回归](REPORT_APPLE_GRID.md)包含快速截断、IPT 状态和旧版对照的复现命令。

从仓库根目录运行。快速模式用 8×8 小网格检查调用和输出，写入临时目录。最后一条命令才生成正式结果。

```sh
julia --project=apple -e 'using Pkg; Pkg.instantiate()'
julia --project=apple --threads=auto test/grid.jl
julia --project=apple --threads=auto benchmarks/apple_grid.jl --quick
julia --project=apple --threads=auto benchmarks/apple_grid.jl
```

正式测试固定周期 604:4:1000 nm、深度 304:4:700 nm、波长 632.8 nm、占空比 0.3、nr=n2=1.457、ng=n1=1。与 [Windows 基准](REPORT_GRID.md) 一致，按正角一级 Littrow 入射，N=Nc=15，输出 −2 到 +2 级。TM 在逐点和网格路径上都指定 Li，避免 AppleAccelerate 标量入口默认的 legacy 离散影响对照。

AppleAccelerate 使用 Float64，最多 16 个 Julia 工作线程并行处理周期。Metal 使用 Float32，分别测试 CPU 特征求解和 GPU Jacobi。每个偏振测量 100×100 网格和 10×10 Metal 子集。每种完整 Metal 标量扫描实测 3 次，其余配置实测 5 次。Metal 计时包含同步，结果在计时后下载。正式模式可能需要数分钟。

结果写入 `benchmarks/results_apple_grid/`，每次正式运行会覆盖同名文件。请保留 `environment.toml`、`samples.csv`、`summary.csv`、`accuracy.csv`。时间单位为微秒。误差表的 reference 列标明与 AppleAccelerate 或 Metal 逐点结果的比较，DR 和 DT 分别取五个级次中的最大绝对差。

## TM 对称化与傅里叶因子分解

使用下方同一 Julia 环境。全阶、快速、扫描和模式计算默认使用
`factorization=:li`，特征求解默认 `:cpu`（MKL）。
`:strict` 保留原离散及旧默认行为，`:direct_p` 用来对比直接乘积。

```powershell
julia --project=benchmarks/results_ipt --threads=16 test/tm.jl
julia --project=benchmarks/results_ipt --threads=16 benchmarks/tm.jl
julia --project=benchmarks/results_ipt --threads=16 benchmarks/tm_confirm.jl
julia --project=benchmarks/results_ipt benchmarks/tm_truncation.jl
```

正式数据位于 [results_tm](results_tm/)，有 [TM 测量与收敛报告](REPORT_TM.md)。
基准包括标量和成对扫描，复测单独区分默认单工作线程与并行 MKL。
历史 CSV 和环境文件中的 SHA 对应默认切换前的版本。旧复测的默认
离散为 `:strict`，Li 数据来自显式选择。

## TE 批量传播

从仓库根目录执行。依赖版本沿用 IPT 实验环境，特征求解默认使用 MKL。

```powershell
julia --project=benchmarks/results_ipt -e 'using Pkg; Pkg.instantiate()'
julia --project=benchmarks/results_ipt --threads=16 test/propagation.jl
julia --project=benchmarks/results_ipt --threads=16 benchmarks/propagation.jl
```

正式测量会更新 `results_propagation/`。可加 `--quick` 在临时目录运行小批次。
逐点基线保存在 `pointwise_te.jl`，与批量版使用相同的矩阵组装和特征求解。
`propagation` 行复用同一组模态，`full` 行比较相同求解器的完整扫描，
`scalar` 行单独测量标量入口。详见[批量传播报告](REPORT_PROPAGATION.md)。

## 原始 CUDA 基准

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

参数扫描实验单独运行：

```powershell
julia --threads=16 test/scan_eigen.jl
julia test/partial_eigen.jl
julia --threads=16 benchmarks/scan_eigen.jl
julia --threads=16 benchmarks/scan_eigen.jl --confirm
```

扫描基准写入 `results_scan_eigen/` 和 `results_scan_eigen_confirm/`，
比较批量 compact Jacobi、Davidson 冷/热启动，以及不同 Julia/MKL 线程配置。
`eigen` 行测量预组装矩阵的整个批次；`rcwa` 行包含矩阵组装、分解和后续传播。
CPU `reuse` 从主存输入到主存输出，`roundtrip` 包含整批下载和上传。
每批耗时除以点数只是吞吐指标，不能作为孤立单次调用延迟。
精度逐点对照同一 Float32 矩阵的 Float64 最低谱，CPU 基线超出实验门槛的
点也保留在 `accuracy.csv`，不静默移除。详见 [扫描报告](REPORT_SCAN_EIGEN.md)。
