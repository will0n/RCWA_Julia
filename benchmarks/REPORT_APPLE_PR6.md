# PR #6 在 Apple M4 Pro 上的回归结果

**建议合并。** 测试分支头 `e19bf9e`，基线 v1.1.0 和当时的 origin/main 均为 `43ef286`，没有独立的 main 差异。Apple 原生 3,138 项、接口补测 8 项全部通过。新旧 1,792 组单点、188 组完整网格逐元素比较，DR、DT 最大绝对差均为 0。未发现稳定的整体性能退化。没有修改求解器或迁移 CUDA 新功能。

## 范围和兼容性

- `apple/`、`common/{jacobi_kernel,device_grid,grid,tm_geometry,full_order}.jl`、`cpu/{modes,grid}.jl` 都与基线相同。AppleAccelerate 沿用 CPU 网格循环，Metal 在深度循环外准备周期模态，输入为 100 个矩阵，分批处理 10,000 个边界系统。
- 共享 `cpu/te_solver.jl` 增加 Val 分派，Apple 默认仍走原有 CPU 特征分解。只有 MKL 加载 cpu/ipt.jl。Appl TM 单点默认 legacy，先截断再还原，单列对照历史公式。其他 TM 路径先回变换再取中心行。网格显式 Li。全阶包装与快速入口 Nc=N 都已覆盖。
- 共享 `common/ipt_kernel.jl` 在 Metal 仍为 L=0、DETAIL=false，中心宽度 5。自适应配对、自动选择和拒绝原因接口没有接入 Apple。Metal TE IPT 限 Nc≤9，TM 不支持 IPT。Metal 已有单点通用共享内存消元，未引入 CUDA 新的单点专用优化。原有二维 SIMD 主元、分块消元、批缓冲复用测试通过。全部 104 组 Metal 网格另以 batch_size=777 验证，选中五级与 1024 全级结果完全一致，含尾批。
- 默认 Metal CPU 求模明确包含主机工作，TE 回读矩阵、上传模态，TM 主机用 Float64 构造几何与二次式。GPU Jacobi/IPT 会读回状态，传播末尾读回各点状态。拒绝后走 GPU Jacobi。未发现额外 CPU 求解回退。依据源码与状态验证，未做驱动级传输跟踪。统一内存允许标量访问。未安装或运行 CUDA、MKL 和第三方 Windows 对照包。

## 计时方法

M4 Pro 14 核 CPU、20 核 GPU，48 GiB，macOS 26.7.1，Julia 1.13.5，Metal.jl 1.13.0，AppleAccelerate 0.5.1。使用 apple 独立环境，Julia 14 线程，BLAS 报告 1 线程。a1 和 amt 分别为 1 和 14 个周期工作任务，均为 Float64，单任务仍在同一 Julia 进程配置下运行。单点 a64/a32 表示 Appl 输入精度。cpu、jacobi、ipt 表示 Metal Float32 的求模策略。

独立目录与模块，预热 3 次后随机交错。单点每组 31 轮，网格 9 轮，另有独立 Metal 11 轮和 CPU 重点复测。完整调用包括分配、内部传输、求模、边界和输出，Metal 每次计时前后同步，最终下载与精度验证在外。原始 CSV 用 μs，分配为 Julia 堆字节，不代表 GPU 占用。汇总给出最短、中位、P25、P75、中位分配和旧/新中位耗时比，旧行比值为 1。全部 22,704 条样本重新核对过中位数。

## 单点

周期 600、深度 500、λ=632.8 nm，f=0.5，nr=n₂=1.457，ng=n₁=1，θ=asin(λ/(2p))。N=15、40，各测 Nc=1、3、5、9、N。TE 用默认 CPU 或支持的 GPU 方法，TM 分别用 Li、strict、direct_p，Appl 额外测 legacy。共 224 组新旧配对。各组加速比中位数 a64 0.999、a32 1.002、Metal CPU 0.999、Jacobi 1.000、IPT 1.001。

| TE 40/3 | 旧 μs | 新 μs |
|---|---:|---:|
| Appl Float64 | 298.67 | 300.29 |
| Appl Float32 | 156.17 | 154.79 |
| Metal CPU | 563.46 | 563.08 |
| Metal Jacobi | 1239.96 | 1241.58 |
| Metal IPT | 1531.67 | 1529.92 |

Appl 全阶 TM 15 strict 首轮比值 0.919，单独交错 101 次后为 104.25→104.67 μs。N=40 全阶 Metal 走大系统设备内存路径，TE、TM strict 的 Jacobi 中位数分别为 10.22、14.02 ms，明显高于 Appl。单点低延迟优先 Appl。

## 100×100 网格

周期 604:4:1000、深度 304:4:700 nm，f=0.3，其余材料、波长、Littrow 定义同上。计时只返回 −2:2。N=10/15/25/40 均测 Nc=2/3/5/7/9，另测 15/15。全阶 TE/TM 时间如下，单位 ms。

| 方法 | TE 旧→新 | TM 旧→新 |
|---|---:|---:|
| Appl 单任务 | 342.68→341.50 | 342.06→341.63 |
| Appl 14 任务，31 轮复测 | 40.06→39.73 | 39.98→40.78 |
| Metal CPU，独立复测 | 28.22→28.28 | 27.83→28.48 |
| Metal Jacobi，独立复测 | 27.11→27.16 | 27.33→27.39 |

首轮 CPU 与 GPU 混测时，TE 15/15 Jacobi 从 27.17 到 38.48 ms，两版均出现约 27 和 40 ms 的样本。隔离 CPU 网格后，104 组 Metal 复测的 CPU 求模、Jacobi、IPT 加速比中位数为 0.995、0.998、0.999。首轮 Appl 单任务和多任务中位比为 1.000、1.003。多任务 TM 10/3 首轮比 0.685，复测 3.29→3.43 ms，四分位区间重叠。调度和负载可能影响这些短任务，未测频率，无法归因于降频。

**消融。** TE 15/15 的 100 个已组装矩阵 Jacobi 求模 0.465→0.480 ms，缓存模态的完整传播 26.68→26.74 ms，单独 1,024 点因子构造 0.159→0.159 ms、边界内核 2.799→2.801 ms。单点 40/3 Appl Float64 TE 特征分解 287→285 μs，固定系统求解约 1.6 μs。Metal TE 同点 Jacobi 求模约 967 μs，IPT 含接管约 1262 μs。各阶段单独同步，不能相加。stages 中 TM modes 包括几何、求模和场恢复，TE modes 使用已组装矩阵。单点 factors 使用相同参数的单元素网格因子内核。CPU 阶段为 TE 独立探针，固定双精度边界系统，极短 phase 达时钟分辨率，最小值 0 无速度意义。

## 精度与 IPT

单点使用 test 下独立稠密 Float64 公式，按实际输入值转双精度；legacy 使用历史 Cholesky 截断公式。另验证正入射、10°、20°、35°，以及 10° 下 nr=1.0001、d=0、nr=ng=1 三个独立情形。网格参考独立组装 Float64 TE 算子、TM 物理基底 Li 算子和稠密边界系统。全部 10,000 点比较 −Nc:Nc，能量用全部保留级次，CSV 记录总 R/T 范围、总量误差和逐级最大差。最大同阶绝对差如下，效率单位为 0–1。

| 方法 | 单点 DR / DT | 网格 DR / DT |
|---|---:|---:|
| Appl Float64 | 5.98e-14 / 8.09e-13 | 2.05e-13 / 1.49e-12 |
| Appl Float32 | 1.30e-6 / 7.14e-6 | 网格固定 Float64 |
| Metal CPU | 3.72e-5 / 2.03e-4 | 7.98e-5 / 5.40e-4 |
| Metal Jacobi | 4.91e-7 / 5.76e-6 | 6.64e-7 / 6.92e-6 |
| Metal IPT，含接管 | 7.70e-8 / 8.36e-7 | 1.77e-7 / 2.17e-6 |

- Metal CPU 最大网格 DT 差在 TE 40/5，Jacobi 同配置仅 2.17e-6。单点最大 DT 差在 35° TE 40/1。两版相同，不能把跨版本零差解释为绝对精度保证。
- 能量偏差最大为单点 2.96e-2、网格 2.13e-2（TM 40/2，Appl Float64 也约 2.13e-2）。全阶 15/15 网格最大为 Appl 3.11e-15、Metal 1.52e-6。网格截断独立抽取 10 周期×3 深度，在相同 N 下与 Nc=N 比较，最大模态 ΔDT 1.10e-2；全阶与 N=60 同输出级次比较，最大傅里叶 ΔDT 1.99e-4。单点同样对照 N=80。有限阶参考不保证收敛。
- 完整基底、回变换前使用 Frobenius 范数 ‖AQ−QΛ‖/‖A‖ 和 ‖QᵀQ−I‖。Appl 单点 Float64 最大 2.21e-15 / 1.66e-13，Float32 为 6.28e-7 / 8.40e-6。Metal 网格 CPU 和 Jacobi 分别为 6.07e-7 / 1.06e-4、3.13e-7 / 3.99e-5。TM CPU 诊断重建其双精度对称问题。IPT 回退后残差属于最终 Jacobi 解。
- 两版 Littrow TE 网格各 20×100=2,000 个独立问题，IPT 验收 0，GPU Jacobi 接管 100%。额外用共享内核 L=0、DETAIL=true 诊断，逐项核对接受掩码，按优先级分为零分母 1,992、残差 8。单点 Littrow 和正入射各 0/8，10°、20° 各 8/8，35° 为 3/8。没有按深度重复计数。

## Windows 对照与下一步

Windows i7-13700K、RTX 4070、Julia 1.12.5、CUDA.jl 5.11.3，见[同参数单点](REPORT_EXTERNAL_RCWA.md)和 [CUDA 网格](REPORT_CUDA_AUTO_GRID.md)。下表单位 ms，CPU 为 Float64、GPU 为 Float32 Jacobi。Windows 单点取含模型构造与求和的对照，Mac 直接返回效率数组，计时边界不同。网格 MKL 取[历史同算例](REPORT_GRID.md) 16 个工作线程，不是本轮 Windows 复测。

| 工作负载 | MKL | Appl | CUDA | Metal |
|---|---:|---:|---:|---:|
| 单点 15/15 TE | 0.3795 | 0.1154 | 0.6493 | 1.0280 |
| 单点 15/15 TM strict | 0.5336 | 0.1143 | 1.0494 | 1.2392 |
| 单点 40/40 TE | 2.0412 | 0.8375 | 2.2607 | 10.2223 |
| 单点 40/40 TM strict | 2.4833 | 0.7548 | 3.3249 | 14.0165 |
| 网格 15/15 TE | 42.43 | 39.73 | 9.10 | 27.16 |
| 网格 15/15 TM Li | 41.58 | 40.78 | 9.49 | 27.39 |

[Windows 单点报告](REPORT_SINGLE_POINT.md)的 Littrow 周期为 800，未混入 600 的结果。[CUDA 配对 IPT](REPORT_CUDA_LITTROW_IPT.md) 在 40/3 单点耗时 300.9 μs，[网格验收](REPORT_IPT_GRID_SWEEP.md)为 2,000/2,000。另参照 [CUDA 双版本](REPORT_CUDA_VERSIONS.md)和[边界消融](REPORT_BOUNDARY_ABLATION.md)，不能把库版本、硬件和工作量的差异归为单一软件收益。

1. 优先评估 Appl 大 N 小 Nc 的 CPU 自适应 IPT，保留现有低模修正与拒绝后求解。Metal 单点已有通用共享内存，优先减少小矩阵提交和同步，不能直接复制 CUDA 启动配置。
2. Metal 配对 IPT 需要重算线程组存储预算。现有 32 KiB 限制下，N=40 已需外部 scratch，扩大旋转块还需验证寄存器和占用率。先处理零分母，再以验收和残差实测决定是否启用。全阶网格主要耗时在传播。
3. 最后按设备、角度、批规模、N/Nc 实测建立 auto 策略。40/3 的 Metal TE 网格 Jacobi 23.98 ms、IPT 24.93 ms，Appl 多任务首轮 7.21 ms。小 Nc 未进入现有 Nc=5–15 的 SIMD 专用路径，值得单独测量。

## 复现

```sh
base=$(mktemp -d)
git archive 43ef286 | tar -x -C "$base"
for t in appl metal grid full_wrappers namespaces dynamic_loading; do
  julia --project=apple --threads=auto test/$t.jl || exit 1
done
julia --project=apple --threads=auto benchmarks/apple_grid.jl --quick
for m in grid point verify stages confirm eigen; do
  julia --project=apple --threads=auto benchmarks/apple_pr6.jl "$base" "$m" || exit 1
done
```

[环境](results_apple_pr6/environment.toml) · [测试摘要](results_apple_pr6/tests.log) · [单点](results_apple_pr6/point_summary.csv) · [网格](results_apple_pr6/grid_summary.csv) · [分段和独立复测](results_apple_pr6/stages_summary.csv) · [所有原始记录](results_apple_pr6/)。同名前缀 samples 为逐轮数据，accuracy 为同阶与基线对照，orders 为逐级数据，truncation 为网格抽查，eigen 和 ipt_detail 为求模诊断。
