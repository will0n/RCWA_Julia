# Apple 独立求模实测（PR #7）

基线为 main 的 df0c279，开发起点为 693f647。AppleAccelerate 和 Metal 现在与 MKL、CUDA 共用独立求模的位置参数、默认 CPU 求解、全谱输出和 TM 默认 Li 约定。历史 Apple 独立 TM 请显式使用 `:strict`。单点衍射和扫描的默认行为未改。示例及限制见[使用指南](../USAGE.md#独立求模)。

## 如何选求解器

- 需要少量 TE 模态时，优先试 AppleAccelerate 的 `:ipt`。按原算子检查残差、正交性、谱间隔和低谱界，失败交给直接求解。均匀介质和任意偏移的级次区间可能触发回退。为保持稳定，Apple 两个入口的 `:auto` 都用主机直接法。
- 直接法使用实对称原位分解。部分谱用 LAPACK 索引范围 1:k。小矩阵的部分谱有时慢于全谱。TE 从 31 行、TM 从 64 行起全谱使用分治法。门槛是本机的保守选择，未逐行调优。
- 需要直接衔接 Metal 运算时可用 `:jacobi` 或 TE `:ipt`。GPU 求解使用 Float32。即使只要 7 列，Jacobi 仍旋转全谱。每组 128 个线程，在 32 KiB 限制内分块，81 行用 9 组并行重做相同旋转，各自写 9 行。TM 从物理变换矩阵开始累积旋转，再用完整 P 归一化。IPT 在共享内存不足时将旋转矩阵 B 放入设备临时缓冲。拒绝后只在 GPU 上重算。小矩阵的上传、调度、状态回读和同步开销明显。
- 对 Float32 输入，主机以 Float64 组装和分解，最后舍入输出。TM 全谱存在性能代价。保留该策略是为了改善物理残差，尤其是最低模态。衍射用的七列 Rayleigh–Ritz 修正仅用于对照。见[分解实验](results_apple_standalone_modes/lapack.csv)，N=40、Li、7 列的 Float32 修正耗时 141.5 μs，残差 4.59e-5，双精度直接法为 284.5 μs、1.11e-13。此实验只计分解及修正，未计几何和 TM 回变换。TE 全谱双精度分治法为 295.3 μs，常规分解为 533.4 μs。

## 测量方法

Apple M4 Pro，14 CPU 核、20 GPU 核、48 GiB，macOS 26.7.1，Julia 1.13.5，AppleAccelerate 0.5.1，Metal 1.13.0，Julia 14 线程，BLAS 1 线程。旧版从独立目录载入，与新版使用不同模块、同一进程和依赖。先单独运行基线，再作随机交错对照。

周期 600 nm，占空比 0.5，nr=n2=1.457，ng=n1=1，波长 632.8 nm。lit 为正一级 Littrow，oblique 为 20°。N 取 10、15、25、40，k 取 1、3、5、7、11、15、19、2N+1。TM 新旧均显式使用同一因子分解。a64 和 a32 分别为 AppleAccelerate 双、单精度输入输出，metal 为 Metal 单精度接口。完整调用预热 3 次，随机交错 21 轮，GPU 含上传与同步，保留设备结果。内存分配量是 Julia 统计的字节数，不含全部 GPU 驻留内存。

[原始计时](results_apple_standalone_modes/raw.csv) 按 id 关联[统计与精度](results_apple_standalone_modes/summary.csv)，含最短时间、中位数、四分位数、分配量和返回尺寸。加速比只在完整输出时计算，为旧版中位数除以对应新版中位数。下表新全谱指默认 CPU，单位 μs。

| 入射 | N | 后端 | 模式 | 旧全谱 | 新全谱 | 全谱加速比 | 直接 7 | IPT 7 | Jacobi 7 | Auto 7 |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| lit | 15 | a64 | te | 63.6 | 38.7 | 1.64× | 69.3 | 26.4 | — | — |
| lit | 15 | a64 | li | 79.1 | 66.6 | 1.19× | 90.1 | — | — | — |
| lit | 15 | a32 | te | 60.8 | 44.6 | 1.36× | 70.5 | 28.0 | — | — |
| lit | 15 | a32 | li | 50.3 | 68.3 | 0.74× | 91.5 | — | — | — |
| lit | 15 | metal | te | 60.4 | 43.2 | 1.40× | 68.0 | 464.5 | 468.7 | 65.9 |
| lit | 15 | metal | li | 51.7 | 68.0 | 0.76× | 91.3 | — | 584.3 | 91.3 |
| lit | 40 | a64 | te | 557.3 | 309.2 | 1.80× | 297.4 | 40.2 | — | — |
| lit | 40 | a64 | li | 495.7 | 375.5 | 1.32× | 347.2 | — | — | — |
| lit | 40 | a32 | te | 589.5 | 316.3 | 1.86× | 292.8 | 43.0 | — | — |
| lit | 40 | a32 | li | 347.0 | 387.0 | 0.90× | 347.5 | — | — | — |
| lit | 40 | metal | te | 600.5 | 313.9 | 1.91× | 292.3 | 698.5 | 1131.5 | 291.0 |
| lit | 40 | metal | li | 353.1 | 386.5 | 0.91× | 352.5 | — | 1914.6 | 347.9 |
| oblique | 15 | a64 | te | 48.1 | 37.8 | 1.27× | 67.1 | 22.7 | — | — |
| oblique | 15 | a64 | li | 75.2 | 66.2 | 1.14× | 89.6 | — | — | — |
| oblique | 15 | a32 | te | 34.5 | 38.1 | 0.91× | 68.5 | 22.5 | — | — |
| oblique | 15 | a32 | li | 52.1 | 66.5 | 0.78× | 89.5 | — | — | — |
| oblique | 15 | metal | te | 35.6 | 40.2 | 0.89× | 69.8 | 454.7 | 472.3 | 68.1 |
| oblique | 15 | metal | li | 49.2 | 66.2 | 0.74× | 89.1 | — | 574.2 | 89.5 |
| oblique | 40 | a64 | te | 396.0 | 302.5 | 1.31× | 293.3 | 37.1 | — | — |
| oblique | 40 | a64 | li | 508.5 | 384.2 | 1.32× | 359.5 | — | — | — |
| oblique | 40 | a32 | te | 261.0 | 307.4 | 0.85× | 287.5 | 38.9 | — | — |
| oblique | 40 | a32 | li | 358.4 | 388.5 | 0.92× | 352.8 | — | — | — |
| oblique | 40 | metal | te | 262.1 | 309.2 | 0.85× | 288.0 | 662.7 | 1141.2 | 289.0 |
| oblique | 40 | metal | li | 372.9 | 386.9 | 0.96× | 357.3 | — | 1858.3 | 352.2 |

### 物理算子误差上限

| 后端 | 方法 | 组数 | Δq | Δμ | 相对残差 | 最大列残差 | 正交 | 归一化 | 子空间 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| a32 | cpu | 256 | 1.90e-06 | 1.56e-04 | 1.01e-07 | 3.11e-07 | 2.14e-07 | 9.95e-08 | 3.75e-10 |
| a32 | ipt | 56 | 4.56e-07 | 9.06e-06 | 1.00e-07 | 1.16e-07 | 1.26e-07 | 6.91e-08 | 0.00e+00 |
| a32 | old | 32 | 1.45e-04 | 1.37e-03 | 8.34e-07 | 8.79e-04 | 6.40e-05 | 3.82e-07 | 3.86e-06 |
| a64 | cpu | 256 | 2.89e-13 | 9.55e-12 | 5.97e-13 | 2.43e-12 | 1.36e-13 | 3.77e-15 | 1.22e-14 |
| a64 | ipt | 56 | 5.17e-14 | 2.13e-13 | 2.99e-13 | 3.66e-13 | 1.01e-12 | 8.88e-16 | 0.00e+00 |
| a64 | old | 32 | 2.08e-13 | 1.23e-11 | 2.27e-15 | 2.07e-12 | 2.07e-13 | 1.33e-15 | 8.12e-15 |
| metal | auto | 256 | 1.90e-06 | 1.56e-04 | 1.01e-07 | 3.11e-07 | 2.14e-07 | 9.95e-08 | 3.75e-10 |
| metal | cpu | 256 | 1.90e-06 | 1.56e-04 | 1.01e-07 | 3.11e-07 | 2.14e-07 | 9.95e-08 | 3.75e-10 |
| metal | ipt | 56 | 1.38e-06 | 2.40e-05 | 2.18e-07 | 1.66e-06 | 4.85e-07 | 2.77e-07 | 0.00e+00 |
| metal | jacobi | 256 | 1.57e-05 | 1.21e-03 | 6.57e-05 | 2.21e-04 | 5.22e-06 | 4.46e-07 | 1.10e-08 |
| metal | old | 32 | 1.45e-04 | 1.37e-03 | 8.34e-07 | 8.79e-04 | 6.40e-05 | 3.82e-07 | 3.86e-06 |

[参考实现](../test/apple_mode_reference.jl) 把实际输入提升到 Float64，独立构造 sinc 卷积、K 及原始物理算子，直接解一般特征问题。相对残差为 ‖AW+W diag(q²)‖/‖AW‖，逐列用相应列的范数。TE 检查欧氏正交，Li 使用 P，另外两种 TM 按 E⁻¹ 度量归一后检查正交。所有 TM 列均另验 vᵀPv。相邻 μ 间距不超过 1e-5×max(1,|μ|) 的连续簇用 QR 投影比较，截断跨越简并簇时检查子空间包含关系，无簇记 0。old_q 以旧版同精度前 k 列为基准，input_q 单独记录输入舍入造成的参考 q 偏移（最大 8.56e-7）。

N=40、Littrow、Float32 Li 全谱由 347.0 增至 387.0 μs，最大 q 误差由 1.45e-4 降至 1.83e-6，最大列残差从 4.60e-4 降至 1.14e-7。全谱改用分治已缩小性能损失。N=15 的小矩阵还要承担双精度转换和分解成本。对精度敏感时推荐直接法。

每个 IPT 配置在计时外单独检查一次。AppleAccelerate Float64、Float32 和 Metal 分别接受 56/56，各回退 0 次。Float32 Littrow 提升精度后，角度舍入会影响半整数配对。现在保留原角度，成对扩展候选集，包括只取 1 或 3 列时内部至少五个候选的情况。未修改验收容差。Metal 另用 maxiter=0 强制回退，验证 disabled 原因、状态和 GPU Jacobi 输出。CPU 共享迭代器仅返回接受与否。

## 四后端对照

N=40，一级 Littrow，TM Li，单位 μs。[Windows 数据](REPORT_STANDALONE_MODES.md) 来自 i7-13700K、RTX 4070、Julia 1.12.5、CUDA.jl 5.11.3，Julia 和 BLAS 均单线程，核心 IPT 均接受。CUDA 默认求解含设备上传，Metal 默认返回主机数组。跨硬件、精度和输出位置的差别不能直接当作优化收益。

| 后端 | 偏振 | 旧完整 | 新默认完整 | 默认 7 | GPU Jacobi 7 | IPT 7 |
|---|---|---:|---:|---:|---:|---:|
| MKL F64 | TE | 768.6 | 740.0 | 385.8 | — | 129.5 |
| AppleAccelerate F64 | TE | 557.3 | 309.2 | 297.4 | — | 40.2 |
| CUDA F32 | TE | — | 821.9 | 453.3 | 1109.6 | 292.1 |
| Metal F32 | TE | 600.5 | 313.9 | 292.3 | 1131.5 | 698.5 |
| MKL F64 | TM | 737.9 | 678.6 | 594.2 | — | — |
| AppleAccelerate F64 | TM | 495.7 | 375.5 | 347.2 | — | — |
| CUDA F32 | TM | — | 758.8 | 615.3 | 1853.0 | — |
| Metal F32 | TM | 353.1 | 386.5 | 352.5 | 1914.6 | — |

## 回归与复现

本机通过 4,323 项断言。独立求模 1,177，appl 793，metal 1,025，grid 1,243，full_wrappers 36，namespaces 46，dynamic_loading 3。包含正负 Littrow、零角、近简并、均匀、弱及高对比、偶数维度、非对称区间、错误输入及显式 GPU 限制。

[100×100 网格](results_apple_standalone_modes/grid.csv) 固定周期 604:4:1000、深度 304:4:700，填充率 0.3，Littrow，级次 −2:2，N=Nc=15，TM Li，批量 1024。预热三次、随机交错 11 轮。下表为旧 → 新中位毫秒数。全部 7 组的 DR、DT 新旧最大绝对差均为 0，未见明显退化。

| 路径 | TE | TM |
|---|---:|---:|
| AppleAccelerate F64 | 41.06 → 40.64 | 40.37 → 40.46 |
| Metal CPU F32 | 28.18 → 28.12 | 27.83 → 27.76 |
| Metal Jacobi F32 | 27.17 → 27.05 | 27.36 → 27.26 |
| Metal IPT F32，Nc=5 | 4.37 → 4.36 | — |

在仓库根目录运行，环境见 [TOML](results_apple_standalone_modes/environment.toml)。

```sh
base=$(mktemp -d)
git archive df0c279 | tar -x -C "$base"
julia --project=apple -e 'using Pkg; Pkg.instantiate()'
for t in apple_standalone_modes appl metal grid full_wrappers namespaces dynamic_loading; do
    julia --project=apple -t auto "test/$t.jl" || exit 1
done
julia --project=apple -t auto benchmarks/apple_standalone_modes.jl "$base"
julia --project=apple -t auto benchmarks/apple_modes_lapack.jl
julia --project=apple -t auto benchmarks/apple_modes_grid.jl "$base"
```

**合并建议**　Apple 端验证通过。合并前建议在 Windows 复验两处共享调整。

1. cpu/modes.jl 提取 TM 归一化函数，公式未改。运行 test/mkl.jl 和 test/standalone_modes.jl，覆盖三种 TM 分解、全谱和部分谱及 CUDA 主机路径。
2. common/ipt_kernel.jl 在预对角化写入后使用矩阵屏障，确保 Metal 设备暂存可见。CUDA 对应屏障仍为 sync_threads()。在 CUDA.jl 5 和 6 复验 test/ipt.jl、test/cuda_auto.jl、test/standalone_modes.jl 及 Littrow 验收统计和回退。本机未安装或运行 MKL、CUDA。
