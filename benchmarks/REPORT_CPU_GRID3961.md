# 3961×3961 Littrow 网格的 CPU 自动并行与工作区复用

本机为 Windows、i7-13700K，Julia 1.12.5，MKL.jl，默认线程池 24。基线为 41a45e1 的 cpu/grid.jl，包含本轮之前的 CUDA 自动分批公共参数解析（CPU 不使用该参数）。AppleAccelerate 与 MKL 使用相同的 CPU 网格循环，本机没有 Apple 原生测量。

参数为周期 604:0.1:1000 nm、深度 304:0.1:700 nm、波长 632.8 nm、填充率 0.3、nr=n2=1.457、ng=n1=1、一级 Littrow、N=40、Nc=3、输出 −2:2、TM Li。每个偏振共 15,689,521 个系统，14×14 复数 LU。每轮分配并输出两组 Float64 数组，合计 1,255,161,680 字节。核对时按块读取临时基线，逐元素比较所有 156,895,210 个输出数值，磁盘读写不计时。

## 结果

| 偏振 | 配置 | 旧秒 | 新秒 | 旧/新 | 旧 GB | 新 GB | 分配减少 % |
|---|---|---:|---:|---:|---:|---:|---:|
| TE | default | 38.806 | 2.471 | 15.70 | 4.787 | 1.572 | 67.2 |
| TE | parallel | 3.016 | 2.466 | 1.22 | 4.787 | 1.572 | 67.2 |
| TE | serial | 47.606 | 45.279 | 1.05 | 4.787 | 1.571 | 67.2 |
| TM | default | 49.049 | 3.116 | 15.74 | 6.461 | 3.674 | 43.1 |
| TM | parallel | 2.726 | 2.846 | 0.96 | 6.461 | 3.674 | 43.1 |
| TM | serial | 45.330 | 39.223 | 1.16 | 6.461 | 3.673 | 43.1 |

- default 保持进程初始 BLAS 上限 16，旧版 workers=1，新版省略 workers，自动选 24 个任务。parallel 固定 24 个任务、BLAS 1。serial 固定一个任务、BLAS 1。每组预热 64×64。旧默认和两版串行均只测一次完整网格，其他列取三次中位数。GB 是十进制 Julia 累积分配，包含输出，不是峰值工作集。
- 相对于旧默认，新默认的 TE、TM 最大绝对差均为 0。显式 BLAS 1 对旧默认的 TE 差为 0，TM 的 DR、DT 最大差为 3.75e-14、7.95e-13，优化前后均有此量级的差异。这里只检查实现等价性，没有用 Nc=3 代替全阶收敛验证。
- 大部分默认提速来自并行。固定 24 个任务时 TE 仍有改善，TM 耗时增加约 4.4%，没有证据说明复用一定会加快所有路径。TM 仍为每个周期单独组装并分解材料算子。
- 系统有其他会话且内存有限。连续运行大数组测试时一次 TM 重复测量发生内存不足，随后分进程复测；表中只使用完整且通过全量核对的轮次。原始新版文件另有 TE 自动任务、BLAS 1 组，TM 在同一任务数下以 parallel 作为对照。不要将单次耗时比视为普适加速比。

本机运行 test/cpu_grid_workers.jl、test/mkl.jl、test/grid.jl 和 test/namespaces.jl，分别通过 64、523、1243、46 项检查，合计 1876 项。单独对预热后的 14×14 复数系统使用相同的矩阵与 RHS 复制，旧 lu! + ldiv! 每次分配 176 字节，新主元复用路径分配 0 字节。此数字仅针对 LU 求解环节。

## 实现

以 128 个小边界系统为估算粒度，按周期数、深度数和两个矩阵维数计算任务量，限制在可用线程数和周期数内。显式传整数仍使用原来的按周期分段方式。程序不修改全局 BLAS 设置。每个任务复用独立主元向量、边界矩阵及其四块、右端、传播因子和导纳，TE 还复用算子矩阵及波矢缓冲。每个深度重新分解，保留非有限和奇异检查。使用 LinearAlgebra 支持用户提供主元向量的 getrf! / getrs!；旧版标准库缺少该重载时走兼容的 lu! 路径。

## 复现

从仓库根目录运行，需预留约 2.51 GB 临时磁盘空间以及充足的物理内存。两轮使用相同的独立临时目录。

```powershell
$base = Join-Path $env:TEMP ("cpu-grid-base-" + [guid]::NewGuid())
$cache = Join-Path $env:TEMP ("cpu-grid-data-" + [guid]::NewGuid())
New-Item -ItemType Directory $base
git archive --format=zip -o "$base/base.zip" 41a45e1 cpu common apple
Expand-Archive "$base/base.zip" $base
julia --project=. --threads=auto benchmarks/cpu_grid3961.jl $base old $cache
julia --project=. --threads=auto benchmarks/cpu_grid3961.jl $base new $cache
julia --project=. --threads=auto test/cpu_grid_workers.jl
```

Mac 使用 apple 环境，执行相同脚本。程序会根据平台选择 AppleAccelerate 或 MKL。参阅[旧版记录](results_mkl3961/old.csv)、[新版记录](results_mkl3961/new.csv)、[测试代码](cpu_grid3961.jl)。
