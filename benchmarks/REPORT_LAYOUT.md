# 四后端命名空间重构对照

基线为提交 `995dd4f`，即普通 TE、TM 入口已统一调用快速求解器的版本。新旧源码分别装入独立模块，旧版使用原先的无前缀接口，新版调用 `RCWA_MKL` 与 `RCWA_CUDA`。不切换算法、截断或精度。本次比较的是运行阶段，不计加载和首次编译。

**两轮各 1,187 条逐点对照中，DR 和 DT 的最大绝对差均为零。** 这里的 1,187 包含不同的求解器和离散配置。复测的 44 对计时中，新旧 p10–p90 区间全部有重叠，没有观察到一致的整体提速或退化。

## 复测耗时

Julia 1.12.5，CUDA.jl 5.11.3，RTX 4070。MKL 使用 Float64 和一个 BLAS 线程，128 点以标量循环运行。CUDA 使用 Float32 配对扫描，CPU 特征求解最多使用 16 个 Julia 工作线程。CUDA 计时包含分配、必要的传输和每次调用后的同步，输出保留在设备端。预热 3 次后随机交错测 21 组。单点每组重复 5 次，独立进程复测时改为 15 次。每组扫描运行一批。

单点与扫描使用 N=40，全阶入口另测 N=Nc=15。p=1、f=0.37、d=0.21、nr=1.65、ng=1.1、n1=1、n2=1.2、θ=0.11 rad，单点 λ=0.71，扫描 λ=0.68–0.74。TM 默认 Li。时间单位 ms，扫描按整批计。正号表示耗时增加。

| 入口 | 后端或离散 | 任务 | Nc | 点数 | 重构前 | 重构后 | 变化 |
|---|---|---|---:|---:|---:|---:|---:|
| MKL_TE | default | 单点 | 1 | 0.3517 | 0.3528 | 0.3% |
| CUDA_TE | cpu | 单点 | 1 | 0.4719 | 0.5044 | 6.9% |
| CUDA_TE | jacobi | 单点 | 1 | 0.6038 | 0.5595 | -7.3% |
| CUDA_TE | ipt | 单点 | 1 | 0.2833 | 0.2819 | -0.5% |
| MKL_TE | default | 单点 | 5 | 0.5200 | 0.5259 | 1.1% |
| CUDA_TE | cpu | 单点 | 5 | 0.6348 | 0.5806 | -8.5% |
| CUDA_TE | jacobi | 单点 | 5 | 0.6758 | 0.7125 | 5.4% |
| CUDA_TE | ipt | 单点 | 5 | 0.3901 | 0.4236 | 8.6% |
| MKL_TE | default | 单点 | 9 | 0.5927 | 0.6627 | 11.8% |
| CUDA_TE | cpu | 单点 | 9 | 0.7821 | 0.7757 | -0.8% |
| CUDA_TE | jacobi | 单点 | 9 | 0.7614 | 0.7534 | -1.1% |
| CUDA_TE | ipt | 单点 | 9 | 0.4853 | 0.4714 | -2.9% |
| MKL_TE | default | 全阶 | 15 | 0.1787 | 0.1884 | 5.5% |
| CUDA_TE | cpu | 全阶 | 15 | 0.4467 | 0.4306 | -3.6% |
| CUDA_TE | jacobi | 全阶 | 15 | 0.5279 | 0.5104 | -3.3% |
| MKL_TE | default | 扫描 | 5 | 61.9658 | 65.4542 | 5.6% |
| CUDA_TE | cpu | 扫描 | 5 | 6.5964 | 6.3726 | -3.4% |
| CUDA_TE | jacobi | 扫描 | 5 | 1.0502 | 1.0408 | -0.9% |
| CUDA_TE | ipt | 扫描 | 5 | 0.8217 | 0.7570 | -7.9% |
| MKL_TM | default | 单点 | 1 | 0.4970 | 0.5130 | 3.2% |
| MKL_TM | strict | 单点 | 1 | 0.4536 | 0.4736 | 4.4% |
| MKL_TM | direct_p | 单点 | 1 | 0.4397 | 0.4578 | 4.1% |
| CUDA_TM | cpu | 单点 | 1 | 1.0205 | 0.9736 | -4.6% |
| CUDA_TM | jacobi | 单点 | 1 | 1.0976 | 1.1061 | 0.8% |
| MKL_TM | default | 单点 | 5 | 0.5884 | 0.6508 | 10.6% |
| MKL_TM | strict | 单点 | 5 | 0.5927 | 0.5838 | -1.5% |
| MKL_TM | direct_p | 单点 | 5 | 0.5929 | 0.5741 | -3.2% |
| CUDA_TM | cpu | 单点 | 5 | 1.0895 | 1.0393 | -4.6% |
| CUDA_TM | jacobi | 单点 | 5 | 1.0732 | 1.1047 | 2.9% |
| MKL_TM | default | 单点 | 9 | 0.7936 | 0.8460 | 6.6% |
| MKL_TM | strict | 单点 | 9 | 0.7422 | 0.7569 | 2.0% |
| MKL_TM | direct_p | 单点 | 9 | 0.7678 | 0.7736 | 0.8% |
| CUDA_TM | cpu | 单点 | 9 | 1.4643 | 1.4607 | -0.2% |
| CUDA_TM | jacobi | 单点 | 9 | 1.2883 | 1.3172 | 2.2% |
| MKL_TM | default | 全阶 | 15 | 0.3287 | 0.3443 | 4.7% |
| MKL_TM | strict | 全阶 | 15 | 0.2864 | 0.4083 | 42.6% |
| MKL_TM | direct_p | 全阶 | 15 | 0.3023 | 0.2651 | -12.3% |
| CUDA_TM | cpu | 全阶 | 15 | 0.6130 | 0.5907 | -3.6% |
| CUDA_TM | jacobi | 全阶 | 15 | 0.6768 | 0.6319 | -6.6% |
| MKL_TM | default | 扫描 | 5 | 85.6383 | 86.1926 | 0.6% |
| MKL_TM | strict | 扫描 | 5 | 79.1107 | 79.6688 | 0.7% |
| MKL_TM | direct_p | 扫描 | 5 | 78.6556 | 76.7851 | -2.4% |
| CUDA_TM | cpu | 扫描 | 5 | 8.5897 | 9.2157 | 7.3% |
| CUDA_TM | jacobi | 扫描 | 5 | 1.6018 | 1.5667 | -2.2% |

波动最大的是 MKL 全阶 TM 的 strict 路径。复测中位数从 0.2864 到 0.4083 ms，增加 42.6%，p10–p90 分别为 0.185–0.524 和 0.212–0.626 ms。另启动纯 CPU 进程复测 21 组，每组连续 100 次，该项从 0.3670 到 0.3267 ms。相同条件下，MKL 单点默认 TM（Nc=5）从 0.6364 到 0.6405 ms，TE（Nc=9）从 0.5878 到 0.5815 ms。短调用耗时差异随测试条件而变。

## 精度

新旧直接对比使用同一后端和相同参数。下表另列相对独立 Float64 物理参考计算的最大绝对误差。参考使用相同离散方式和截断，CUDA 输入按实际传入的 Float32 值转换为 Float64。未评估相对连续物理解的截断误差。

| 路径 | 新旧 DR 差 | 新旧 DT 差 | DR 对参考 | DT 对参考 |
|---|---:|---:|---:|---:|
| MKL_TE / default | 0 | 0 | 0 | 0 |
| CUDA_TE / cpu | 0 | 0 | 2.983e-6 | 4.058e-5 |
| CUDA_TE / jacobi | 0 | 0 | 6.374e-8 | 1.198e-6 |
| CUDA_TE / ipt | 0 | 0 | 3.621e-8 | 9.644e-7 |
| MKL_TM / default | 0 | 0 | 9.107e-15 | 8.782e-14 |
| MKL_TM / strict | 0 | 0 | 5.045e-15 | 7.028e-14 |
| MKL_TM / direct_p | 0 | 0 | 6.046e-15 | 6.228e-14 |
| CUDA_TM / cpu | 0 | 0 | 9.131e-8 | 8.135e-7 |
| CUDA_TM / jacobi | 0 | 0 | 1.458e-7 | 1.639e-6 |

## 复现

```powershell
$base = Join-Path $env:TEMP 'rcwa-base-995dd4f'
New-Item -ItemType Directory -Path $base
git archive --format=zip -o "$base\base.zip" 995dd4f
Expand-Archive -LiteralPath "$base\base.zip" -DestinationPath $base
julia --project=. --threads=16 test/namespaces.jl
julia --project=. --threads=16 benchmarks/layout.jl $base
julia --project=. --threads=16 benchmarks/layout.jl $base --confirm
julia --project=. --threads=16 benchmarks/layout_mkl.jl $base
```

[首轮计时](results_layout/summary.csv) · [独立复测](results_layout_confirm/summary.csv) · [逐点精度](results_layout_confirm/accuracy.csv) · [纯 CPU 复测](results_layout_confirm/mkl_repeat.csv) · [环境及哈希](results_layout_confirm/environment.toml) · [测试摘要](results_layout/tests.log)

AppleAccelerate、Metal 尚未在 Mac 原生环境验证。请在 Mac 上运行 `julia --project=apple test/namespaces.jl` 及 Apple 专项测试。
