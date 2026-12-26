# PR #7 Windows 最终回归

在 `codex/standalone-modes-mkl-cuda` 上以 Mac 提交 26d7e87 为起点，Windows 前版 693f647 和 main df0c279 均用 git archive 解压到独立临时目录，分别加载到不同 Julia 模块。本文“新版”含下述 Windows 端的小范围修复。

## 接口与代码审查

- 693f647 到 26d7e87 的 Windows 生产路径差异只有两处。cpu/modes.jl 抽出 `_normalized_tm_modes`，Li 仍用 R⁻ᵀ 恢复物理场，直接返回；strict、direct_p 仍以 P 逐列归一化，没有新增 P 乘法或 W 复制。CUDA HostModes 和 Apple HostModes 都复用这段代码。独立求模保留 M 行，衍射入口仍按 Nc 保留中心行。
- common/ipt_kernel.jl 在预对角化前写入工作矩阵 B 后使用 `_matrix_barrier(scratch)`。CUDA 下两个屏障都调用 sync_threads()。Metal 非空 scratch 需要设备内存屏障。公共 Jacobi、IPT 阈值及拒绝后的回退未改。本轮在 CUDA 测试内额外直接启动带设备 scratch 的内核，用 NaN 预填缓冲区，核对正负 Littrow 和斜入射，重复 3 次。生产 CUDA 仍使用 nothing。结果适用于实测，不构成无竞争或无死锁的形式证明。
- 补齐独立 CUDA TE 显式 IPT 的偶数 k。M 为 5 至 81 的奇数时，偶数 k≤18 多求一列再裁剪，保持 M 行。底层内核与自动策略未改。新增非有限输入检查，补齐原来未参与运算的 n2 和 TE 参数空缺。cpu/modes.jl 是共享文件，Apple 外层已有同等校验；未动 Apple 算法和默认值。
- 四个独立入口均保留原位置参数，默认 CPU，TM 默认 Li。AppleAccelerate 与 Metal 的主机路径输出 CPU 数组，Metal 显式 GPU 求模返回 MtlArray。CUDA 默认也返回 CuArray。MKL 独立 IPT 直接按输入精度构造算子，不会像 Apple 路径先提升 Float32。未改生产配对逻辑。主机接收及回退原因由[诊断脚本](windows_pr7_ipt.jl)在单独模块中标注，每例核对验收标记及特征值与原函数完全一致。

## 环境与测试

Windows、i7-13700K、RTX 4070，驱动 591.74，CUDA Runtime 13.1.0，Julia 1.12.5，MKL.jl 0.9.1。基准使用 CUDA.jl 5.11.3，BLAS 单线程。初始仓库清单锁定的 CUDA.jl 缺失，先在临时项目副本中按清单安装到临时 depot，再运行仓库项目。未更新仓库依赖或用户项目。[环境](results_windows_pr7/environment.toml) · [测试分组明细](results_windows_pr7/tests.csv)

| 脚本或测试组 | 通过数 |
|---|---:|
| mkl / mkl_cuda | 523 / 48 |
| standalone_modes / ipt | 1047 / 504 |
| cuda_auto / single_point / tm | 43 / 202 / 583 |
| propagation / cuda_grid_boundary | 152 / 718 |
| full_wrappers / namespaces / grid | 38 / 46 / 1243 |
| dynamic_loading / runtests | 3 / 163 |
| small_eigen / partial_eigen / scan_eigen 各自新增 | 470 / 478 / 2798 |
| cuda_compat 版本、cuBLAS 绑定两项 | 2 |

按脚本去除重复包含后共 9,061 项。仓库环境 cuda_compat 及 test/cuda_versions.jl 创建的两个独立环境（5.11.3、6.3.1）各通过 3,776 项，包含上述多个脚本。含跨环境及重复调用的成功执行次数为 18,022。6.x 临时环境按仓库脚本移除仅供对照、依赖 CUDA 5 的第三方包。

## 独立求模测量方法

p=600 nm，λ=632.8 nm，f=0.5，nr=n2=1.457，ng=n1=1。主表 N=10、15、25、40，一级 Littrow 及 20°，k=1、3、5、7、11、15、19 和全谱。另测 k=2、4，非对称偶数维区间、负 Littrow、正入射、近简并、均匀、弱及高对比。TE 和三种 TM 分解分别计时。每种方法预热 3 次，随机交错 21 轮。GPU 计入必要的主机组装、传输及同步，结果保留在设备。Jacobi 仍转完整谱，81 行可能分块重复旋转。分配是 Julia 主机字节，不含完整显存占用。

直接复用 [Mac 的平台无关参考函数](../test/apple_mode_reference.jl)，没有移动文件。按实际输入精度转 Float64，独立构造物理算子；以 −q² 为特征值，残差为 ‖AW+W diag(q²)‖F/‖AW‖F，另报最差逐列相对残差。TE 正交度量为 I，Li 为 P，strict 和 direct_p 为 E⁻¹，Gram 矩阵先按各列度量长度归一。TM 的单列归一化均按 P。简并簇通过 QR 投影检查包含关系，截断穿过简并簇时不比较单列符号。计时外对显式 IPT 另行获取状态。所有速度比仅配对相同输出规模、输入精度、算法及因子分解。

### 与 Windows 前版的对照

共 6,840 条统计、每条 21 个计时。新版 3,374 条中有 3,346 条可与 693f647 严格配对，另 28 条为新支持的偶数 CUDA IPT。逐组比较七个精度指标，3,343 组完全一致。另 3 组为单列 MKL 双精度的弱对比 strict、高对比 strict 和 direct_p，特征值误差一致，残差或正交归一化等指标只有舍入差异。

以下统计常规 4 个 N × 2 个角度、7 个奇数 k 与全谱，不包括额外偶数和极端算例。速度比取前版中位数除以新版中位数，再跨配置取中位数；大于 1 表示新版快。字节差为新版减前版的中位数。最右七列分别取各指标最大值，可能来自不同配置。Jacobi 与 auto 行包含 TM 三种分解。IPT 仅统计 TE 部分谱。

| 路径 | 组数 | 速度比 | ΔB | Δq | Δμ | 残差 | 逐列 | 正交 | 归一 | 簇投影 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mkl F64 cpu | 256 | 0.998 | 0 | 1.84e-13 | 1.11e-11 | 4.56e-13 | 1.67e-12 | 3.73e-13 | 2.22e-15 | 5.32e-15 |
| mkl F64 ipt | 56 | 1.008 | 0 | 7.33e-14 | 2.42e-13 | 2.99e-13 | 3.66e-13 | 1.04e-12 | 7.77e-16 | 0.00e+0 |
| mkl F32 cpu | 256 | 0.997 | 0 | 1.49e-4 | 1.68e-3 | 2.31e-4 | 8.11e-4 | 1.09e-4 | 1.15e-6 | 4.33e-6 |
| mkl F32 ipt | 56 | 0.993 | 0 | 1.58e-6 | 3.08e-5 | 2.34e-6 | 2.39e-5 | 7.93e-5 | 1.84e-7 | 0.00e+0 |
| cuda F32 cpu | 256 | 0.998 | 0 | 1.90e-6 | 1.56e-4 | 1.01e-7 | 3.11e-7 | 2.14e-7 | 9.95e-8 | 3.75e-10 |
| cuda F32 jacobi | 256 | 1.002 | 0 | 1.57e-5 | 1.21e-3 | 6.21e-5 | 1.99e-4 | 4.89e-6 | 4.65e-7 | 1.13e-8 |
| cuda F32 auto | 256 | 1.007 | 16 | 1.57e-5 | 1.21e-3 | 6.21e-5 | 1.99e-4 | 4.89e-6 | 4.65e-7 | 1.13e-8 |
| cuda F32 ipt | 56 | 0.990 | 0 | 1.38e-6 | 2.40e-5 | 2.15e-7 | 1.66e-6 | 4.11e-7 | 2.57e-7 | 0.00e+0 |

核心 172 对（N=15/40，k=7/全谱）的速度比中位数为 1.001×，没有出现中位耗时增加超过 10% 且新版 P25 高于旧版 P75 的组。MKL Float64、MKL Float32、CUDA 的分配字节差中位数分别为 0、0、+16 B。额外的输入合法性检查没有导致整块场矩阵复制。

**特殊输入风险**　N=15、nr=1.000001、ng=1、正一级 Littrow、MKL Float32、TM direct_p、k=2 的整矩阵相对残差在两版均为 8.79e-4，最大逐列值 1.24e-3。该扩展样本超过 5e-4 的相对残差参考线，不能把“回归套件通过”解释为每个额外样本均小于该值。该组原始双精度输入为 8.96e-14。比较同一 Float32 输入再提升的 CUDA 主机求解路径为 2.61e-8。未改动此非默认方法或原验收阈值；对近简并敏感的计算建议用 Float64，并检查子空间和逐列残差。

### IPT 验收

与 Mac 对齐的标准 56 组（N=10/15/25/40，两角度，k=1/3/5/7/11/15/19）中，MKL Float64、MKL Float32、CUDA Float32 各接受 56/56。负一级 Littrow 的 CPU 两种精度也各接受 28/28。单独记录的 CPU 诊断还含额外的负 Littrow 和偶数 k，全部 161 组中 Float32 接受 136，另有锚点近重合 18、配对后全谱 1、谱界 6；Float64 接受 145，另有锚点近重合 4、配对后全谱 1、谱间隔 5、谱界 6。主基准中 CUDA 显式 IPT 共接受 101/126，另有 18 次零分母、6 次谱界、1 次残差拒绝。这些拒绝全部走 GPU Jacobi，未更改物理角度或精度阈值。

### 63 轮独立复测与四后端对照

核心组改用种子 724、每种方法 63 轮再测，原始数据与主表分开。172 对的七项精度指标逐组相同。与 693f647 比，MKL Float64、MKL Float32、CUDA Float32 的速度比中位数分别为 1.003、1.006、1.001，分配量差中位数均为 0 B。没有一组同时满足中位耗时增加超过 10% 且新 P25 高于旧 P75。独立 TM helper 提取与 CUDA 屏障替换均未呈现稳定退化。

与 df0c279 完整 MKL 输出相比，核心全谱各 16 对的 Float64、Float32 中位加速比为 1.030×、1.047×，分配差中位数为 −40,831、−22,975 B。原 CUDA 主线当时没有独立完整场接口。举例，40/7 Littrow 的 MKL Float64 TE IPT 为 107.4 μs，而 df0c279 全部 81 列为 850.9 μs。两者工作量不同，不当作同规模加速。该点同规模全谱新版为 873.7 μs，TM Li 全谱则由 700.5 降至 604.4 μs。

下表是一级 Littrow N=40、k=7、TM Li 的完整调用中位数（μs），都返回 81×7。Windows 选用上述 63 轮复测。Apple 来自 [Mac 原生报告](REPORT_APPLE_STANDALONE_MODES.md) 的 21 轮测量，M4 Pro（14 CPU 核、20 GPU 核、48 GB），macOS 26.7.1、Julia 1.13.5、AppleAccelerate 0.5.1、Metal 1.13.0。平台、运行时和返回位置不同，不将横向比值解释为算法收益。

| 平台 | TE 默认 | TE Jacobi | TE IPT | TM 默认 | TM Jacobi | 输出 |
|---|---:|---:|---:|---:|---:|---|
| MKL Float64 693f647 | 383.1 | — | 108.0 | 601.6 | — | 主机 |
| MKL Float64 新 | 381.8 | — | 107.4 | 641.5 | — | 主机 |
| AppleAccelerate Float64 | 297.4 | — | 40.2 | 347.2 | — | 主机 |
| CUDA Float32 693f647 | 449.9 | 1164.7 | 351.0 | 677.1 | 1878.7 | 设备 |
| CUDA Float32 新 | 445.3 | 1136.0 | 359.3 | 690.2 | 1889.9 | 设备 |
| Metal Float32 | 292.3 | 1131.5 | 698.5 | 352.5 | 1914.6 | 默认主机，显式 GPU 设备 |

[复测原始数据](results_windows_pr7/repeat/modes_raw.csv) · [复测统计](results_windows_pr7/repeat/modes.csv)

## 衍射与 100×100 网格

周期 604:4:1000、深度 304:4:700 nm，f=0.3，波长 632.8 nm，nr=n2=1.457，ng=n1=1，正一级 Littrow，TM Li，batch_size=1024，输出 −2:2（Nc=1 时 −1:1）。网格另测 N=15、Nc=5/9 和 N=40、Nc=1/5/9。MKL 网格用 16 个工作线程，CUDA 主机求模用 1 个。每个版本预热 3 次，网格交错 9 轮，单点和配对交错 21 轮。下表单位为 ms，cpu 代表 CUDA + MKL，mkl 代表 CPU 全流程。

| 偏振 | Nc | 路径 | 693f647 | 新版 | 速度比 | 全保留级次能量偏差 |
|---|---:|---|---:|---:|---:|---:|
| TE | 5 | ipt | 2.397 | 2.600 | 0.922 | 2.26e-5 |
| TE | 9 | ipt | 4.499 | 4.475 | 1.005 | 1.89e-6 |
| TE | 15 | mkl | 40.480 | 43.683 | 0.927 | 3.11e-15 |
| TE | 15 | cpu | 18.935 | 23.083 | 0.820 | 1.29e-6 |
| TE | 15 | jacobi | 9.189 | 9.149 | 1.004 | 1.01e-6 |
| TE | 15 | auto | 8.977 | 9.185 | 0.977 | 1.01e-6 |
| TM | 15 | mkl | 40.770 | 41.914 | 0.973 | 2.89e-15 |
| TM | 15 | cpu | 23.129 | 26.871 | 0.861 | 1.37e-6 |
| TM | 15 | jacobi | 10.012 | 9.948 | 1.006 | 1.65e-6 |
| TM | 15 | auto | 9.372 | 9.337 | 1.004 | 1.65e-6 |

53 组网格、35 组单点和 35 组配对的 DR 和 DT 新旧最大绝对差均为 0。三类速度比中位数依次为 0.996、0.996、0.999，主机分配字节差中位数为 0、+16、0。单点周期 600、深度 500 nm、f=0.5。配对使用 622.8 至 642.8 nm 的 16 个波长及各自 Littrow 角；MKL 用逐点循环拼接，CUDA 用批量入口。能量单独输出全部 −Nc:Nc 再求和，未改变 Nc。所有组新旧能量偏差一致；强截断 Nc=1 最大达 0.2314，不能因两个版本一致就认为截断收敛。

Mac 端 M4 Pro 同一 15/15 网格 TE/TM 的 AppleAccelerate 为 40.64/40.46 ms，Metal 主机求模为 28.12/27.76 ms，Metal Jacobi 为 27.05/27.26 ms。Mac 网格对照基线是 df0c279，Windows 为 693f647。

首轮速度比低于 0.90 的 8 组加测 63 轮，改用种子 729。两个版本均保持同样的外层同步、求模和内核编译参数。未发现新的同步点；复测没有新版 P25 慢于旧版 P75 的组，分配变化最多 528 B。没有证据表明最初差异来自持续的算法退化；不排除小幅差异。

| 路径 | 偏振 | N | Nc | 求解器 | 首轮速度比 | 复测速度比 |
|---|---|---:|---:|---|---:|---:|
| grid | TE | 15 | 15 | cpu | 0.820 | 0.996 |
| grid | TE | 40 | 1 | mkl | 0.886 | 0.951 |
| grid | TE | 40 | 1 | auto | 0.698 | 0.946 |
| grid | TM | 15 | 5 | mkl | 0.827 | 0.956 |
| grid | TM | 15 | 15 | cpu | 0.861 | 1.006 |
| paired | TM | 15 | 15 | cpu | 0.887 | 1.009 |
| single | TM | 40 | 1 | cpu | 0.811 | 0.972 |
| single | TM | 40 | 5 | cpu | 0.894 | 1.041 |

[复测原始时间](results_windows_pr7/repeat/grid_raw.csv) · [复测统计](results_windows_pr7/repeat/grid.csv)

## 合并判断

Windows 已验证 Mac 的两处共享调整。Mac 的 4,323 项通过记录来自 26d7e87。本轮新的共享输入检查与 Apple 外层一致，不影响合法输入；建议在 Mac 方便时定向复核 test/apple_standalone_modes.jl 的合法与非有限输入。不需要为 CUDA 独立入口或报告重跑整套 Mac 基准。保留上述非默认 Float32 弱对比风险说明，建议转入评审，评审通过后可合并。

## 复现

从 PR 分支仓库根目录执行。测试脚本使用独立 Julia 进程。基准按顺序运行，避免并发计时。

```powershell
foreach ($v in '693f647','df0c279') {
    $dir = Join-Path $env:TEMP "winpr7-$v"
    New-Item -ItemType Directory $dir -ErrorAction Stop
    git archive --format=zip -o "$dir/base.zip" $v cpu common cuda
    Expand-Archive "$dir/base.zip" $dir
}
$prev = Join-Path $env:TEMP 'winpr7-693f647'
$base = Join-Path $env:TEMP 'winpr7-df0c279'
julia --project=. --threads=auto -e 'module MK;include("test/mkl.jl");end;include("test/mkl_cuda.jl");include("test/cuda_grid_boundary.jl");include("test/full_wrappers.jl");include("test/namespaces.jl");include("test/grid.jl")'
julia --project=. --threads=16 -e 'include("test/dynamic_loading.jl");module A;include("test/partial_eigen.jl");end;module B;include("test/scan_eigen.jl");end'
julia test/dynamic_loading.jl
julia --project=. --threads=16 test/cuda_compat.jl 5.11.3
julia --project=. test/cuda_versions.jl
julia --project=. --threads=1 benchmarks/windows_pr7_ipt.jl
julia --project=. --threads=1 benchmarks/windows_pr7_modes.jl $prev $base
julia --project=. --threads=16 benchmarks/windows_pr7_grid.jl $prev
julia --project=. benchmarks/windows_pr7_summary.jl
$env:PR7_CORE='1'
julia --project=. --threads=1 benchmarks/windows_pr7_modes.jl $prev $base
$env:PR7_REPEAT='1'
julia --project=. --threads=16 benchmarks/windows_pr7_grid.jl $prev
Remove-Item Env:PR7_CORE,Env:PR7_REPEAT
```

[求模原始计时](results_windows_pr7/modes_raw.csv) · [求模精度与统计](results_windows_pr7/modes.csv) · [同规模对照](results_windows_pr7/modes_pairs.csv) · [CPU IPT 验收](results_windows_pr7/cpu_ipt.csv) · [衍射原始计时](results_windows_pr7/grid_raw.csv) · [衍射汇总](results_windows_pr7/grid.csv) · [衍射对照](results_windows_pr7/grid_pairs.csv)
