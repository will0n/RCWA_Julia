# CUDA TE 单点 Littrow 配对与自适应 IPT

在 RTX 4070、Julia 1.12.5、CUDA.jl 5.11.3 上用 Float32 参数 `p=600, f=0.5, d=500, nr=n2=1.457, ng=n1=1, λ=632.8`，角度 `asin(0.5f0*λ/(n1*p))`，Int32 级次 N=40、Nc=3。四个版本均使用同一共享内存边界路径。预热后随机交错测试 31 轮，每轮每种方法 7 次，每次独立计时并同步 GPU。结果为 217 次完整调用的中位数和最小值，单位 μs，不计首次编译和结果下载。

| 版本 | 求解器 | 中位数 | 最小值 | 相对 Float64 最大绝对差 | 能量偏差 |
|---|---|---:|---:|---:|---:|
| 旧 | Jacobi | 561.8 | 425.4 | 9.23e-8 | 7.68e-6 |
| 旧 | IPT → Jacobi | 632.2 | 540.3 | 9.23e-8 | 7.68e-6 |
| 新 | Jacobi | 519.3 | 428.6 | 9.23e-8 | 7.68e-6 |
| 新 | IPT 通过 | 300.9 | 232.0 | 1.93e-7 | 7.73e-6 |

新版 IPT 相对旧版 IPT 加速 2.10×，相对同轮新版 Jacobi 加速 1.73×。Jacobi 本身没有修改，其前后差异反映测量波动。最大绝对差取 DR、DT 所有 7 个级次，与同一截断下的 Float64 参考对照。新版 IPT 与 Jacobi 最大绝对差 2.68e-7。能量偏差为 |ΣDR + ΣDT − 1|，包含模态截断影响。

原中心 5×5 方案在 IPT 更新中出现零分母，随后执行 GPU Jacobi。新方案逐点识别正负一级 Littrow，将该点的旋转范围扩至 −5 至 +6 级，计算 8 个候选模态并返回所需的 7 个。原矩阵残差、正交性、谱间隔和低阶谱界检查保持不变。未通过的点仍由 GPU Jacobi 处理。此结果只适用于该单点，不能据此推断其他参数的通过率。

## 复现

基线为本轮修改前的本地快照，包含上一轮单点共享内存边界优化。两个版本只在 `cuda/ipt.jl` 和 `common/ipt_kernel.jl` 上有求解逻辑差异。可在当前工作树中按以下方式重建基线。

```powershell
$base = Join-Path $env:TEMP ("rcwa-ipt-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $base
Copy-Item -Path cuda,common -Destination $base -Recurse
git archive --format=zip -o "$base\old.zip" 43ef286 cuda/ipt.jl common/ipt_kernel.jl
Expand-Archive -LiteralPath "$base\old.zip" -DestinationPath $base -Force
julia --project=. --threads=1 benchmarks/cuda_littrow_ipt.jl $base
julia --project=. --threads=16 -e 'include("test/ipt.jl"); include("test/propagation.jl"); include("test/grid.jl")'
```

本机通过 1,829 项检查，包括正负 Littrow 入射、同批不同入射角、强制回退、完整及截断特征向量、传播及二维网格。Metal 仍默认使用原有 5×5 路径，未在本机运行。

[全部样本](results_cuda_littrow_ipt/samples.csv) · [时间与精度](results_cuda_littrow_ipt/summary.csv) · [诊断结果](results_cuda_littrow_ipt/diagnostics.csv) · [诊断接口](../cuda/README.md)

CSV 中 version 1 是旧版，2 是新版。Jacobi 行的 ipt_flag 为 −1 表示不适用。诊断在计时外运行，使用同一标量入口传入的实际特征矩阵。旧版只提供回退标志，具体失败原因由新版 `adaptive=false` 重放原算法取得。
