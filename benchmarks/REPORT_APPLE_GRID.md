# Apple M4 Pro 上的四后端重构与周期–深度扫描

测试对象为 [PR #5](https://github.com/will0n/RCWA_Julia/pull/5) 的 `5522fbd`，对照为 `995dd4f`。本次只补充测量、验证和文档。六组原生回归通过 2,437 项。两轮重构前后对照每轮 923 条，DR、DT 新旧最大绝对差均为 0，未观察到稳定的性能退化。

## 100×100 全阶结果

表中为整张网格墙钟中位数，单位 ms。Windows 取自[原始报告](REPORT_GRID.md)，本轮只在 Mac 上实测。

| 平台与后端 | 精度 | 特征求解 | TE 逐点 | TE 网格 | TM 逐点 | TM 网格 |
|---|---|---|---:|---:|---:|---:|
| Windows MKL | Float64 | MKL | 1232.78 | 42.43 | 662.49 | 41.58 |
| Windows CUDA | Float32 | MKL | 11772.25 | 21.52 | 7748.32 | 14.64 |
| Windows CUDA | Float32 | GPU Jacobi | — | 15.70 | — | 13.98 |
| Mac AppleAccelerate | Float64 | Accelerate | 180.49 | 39.37 | 181.88 | 37.06 |
| Mac Metal | Float32 | CPU | 9539.93 | 138.56 | 8653.29 | 137.77 |
| Mac Metal | Float32 | GPU Jacobi | — | 137.54 | — | 137.74 |

表中及 CSV 的 accelerate 表示 AppleAccelerate，cpu、jacobi、ipt 为 Metal 的三条路径。相同特征求解器下，Mac 网格相对本次逐点调用的 TE/TM 加速分别为 AppleAccelerate 4.58×/4.91×、Metal 68.85×/62.81×。此算例在 Mac 上首选 AppleAccelerate。Metal 两种求解器的全阶耗时接近，改用 Jacobi 对 TE 精度帮助更大。每张网格只有 100 个模态问题，仍有 10,000 个 62 阶复边界系统，切换求解器只影响部分工作。没有对内核分段计时。不同硬件、库、线程数、精度和逐点基线不同，跨平台差异不能直接归因于算法。

- Mac16,7，M4 Pro，14 核 CPU、20 核 GPU、48 GiB，macOS 26.7.1，Julia 1.13.5，AppleAccelerate 0.5.1，Metal.jl 1.13.0。自动线程数与工作线程数均为 14，基准 BLAS 单线程。Metal 的 TM 几何与二次式在主机用 Float64 计算，设备执行 Float32。
- Windows RTX 4070，Julia 1.12.5，CUDA.jl 5.11.3，16 Julia 线程，BLAS 单线程。网格记录未注明 Windows CPU 型号。Windows 逐点基线为 `aab516c`，Mac 逐点与网格均用 `5522fbd`。
- 周期 604:4:1000 nm，深度 304:4:700 nm，λ=632.8 nm，f=0.3，nr=n₂=1.457，ng=n₁=1，θ=asin(λ/(2n₁p))，N=Nc=15，输出 −2:2，TM 显式 `:li`，GPU 每批最多 1024 点。CPU 按周期并行，Metal 逐点串行调用。计入模态、传播、边界解、分配、内部传输及结果写入，Metal 显式同步，设备结果下载和误差统计在计时外。
- 完整网格预热两次，分组随机交错采样 5 次。Metal 逐点在 10×10 子集预热，整网格实测 3 次。另有独立 8×8 快速运行。分位数由样本直接计算，3 次样本只作描述。

## 精度与能量

相对同一台 Mac 的 Float64 逐点结果，效率以 0–1 表示。每个 DR、DT 均为 100×100×5，顺序与标量中心 14:18 行逐项对照，全部有限。此算例中对未返回的级次有 |m−1/2|≥2.5，最小横向波数比 2.5×632.8/1000 大于 1.457，故五级已覆盖全部传播级次。能量列为各点 |Σ(DR+DT)−1| 的最大值。

| 偏振 | 网格 | 最大 ΔDR | 最大 ΔDT | 能量偏差 |
|---|---|---:|---:|---:|
| TE | Accelerate | 3.02e-16 | 1.89e-15 | 2.89e-15 |
| TE | Metal CPU | 2.65e-6 | 3.03e-5 | 1.28e-6 |
| TE | Metal Jacobi | 1.99e-7 | 1.85e-6 | 1.25e-6 |
| TM | Accelerate | 2.53e-15 | 5.18e-14 | 3.11e-15 |
| TM | Metal CPU | 2.69e-7 | 1.27e-6 | 1.33e-6 |
| TM | Metal Jacobi | 2.68e-7 | 2.17e-6 | 1.52e-6 |

Metal CPU 网格与 Metal 默认逐点的 DR、DT 完全相同，二者对 Float64 的偏差一致。Metal Jacobi 与 Metal 默认逐点相比，TE 最大 ΔDR/ΔDT 为 2.71e-6/3.02e-5，TM 为 1.78e-7/1.97e-6。Mac Float64 网格零级透射率 TE 为 8.93333087%–75.84805978%，TM 为 30.23954376%–93.74812946%，与提供的 Windows 范围按显示位数一致。未取得 Windows 全阵列做跨平台逐点相减。

## 快速截断与 IPT

保持 N=15，每种配置均与同求解器、同 Nc 的 10,000 次标量调用比较。表内误差均为最大绝对差。全阶对照沿用同一求解器，IPT 受 Nc≤9 限制，以全阶 GPU Jacobi 为参照。另见 [同阶 Float64 差值与分位数](results_apple_grid/truncation.csv)。

| 偏振 | 求解 | Nc | ms | 同阶标量 ΔDR / ΔDT | 全阶 ΔDR / ΔDT | 能量偏差 |
|---|---|---:|---:|---:|---:|---:|
| TE | accelerate | 5 | 6.89 | 2.22e-16 / 1.55e-15 | 1.54e-05 / 6.61e-05 | 2.23e-05 |
| TE | cpu | 5 | 38.00 | 0.00e+00 / 0.00e+00 | 1.58e-05 / 6.79e-05 | 2.32e-05 |
| TE | jacobi | 5 | 37.68 | 0.00e+00 / 0.00e+00 | 1.55e-05 / 6.62e-05 | 2.26e-05 |
| TE | ipt | 5 | 37.31 | 0.00e+00 / 0.00e+00 | 1.55e-05 / 6.62e-05 | 2.26e-05 |
| TE | accelerate | 9 | 17.74 | 1.87e-16 / 1.67e-15 | 9.29e-07 / 4.08e-06 | 1.44e-06 |
| TE | cpu | 9 | 72.53 | 0.00e+00 / 0.00e+00 | 3.40e-06 / 3.37e-05 | 3.31e-06 |
| TE | jacobi | 9 | 71.16 | 0.00e+00 / 0.00e+00 | 9.70e-07 / 4.17e-06 | 1.84e-06 |
| TE | ipt | 9 | 71.48 | 0.00e+00 / 0.00e+00 | 9.70e-07 / 4.17e-06 | 1.84e-06 |
| TM | accelerate | 5 | 6.79 | 5.09e-15 / 9.47e-14 | 3.35e-04 / 1.42e-03 | 1.26e-03 |
| TM | cpu | 5 | 39.01 | 0.00e+00 / 0.00e+00 | 3.35e-04 / 1.42e-03 | 1.26e-03 |
| TM | jacobi | 5 | 38.09 | 0.00e+00 / 0.00e+00 | 3.35e-04 / 1.42e-03 | 1.26e-03 |
| TM | accelerate | 9 | 18.05 | 4.62e-15 / 1.03e-13 | 5.68e-05 / 4.32e-04 | 2.00e-04 |
| TM | cpu | 9 | 73.63 | 0.00e+00 / 0.00e+00 | 5.69e-05 / 4.32e-04 | 2.00e-04 |
| TM | jacobi | 9 | 71.37 | 0.00e+00 / 0.00e+00 | 5.69e-05 / 4.32e-04 | 2.00e-04 |

IPT 两种 Nc 各自重建相同的 100 个 TE 矩阵并读取状态，均为 0 个直接接受、100 个 GPU Jacobi 接管。表中 IPT 时间包含尝试与接管，不能解释为纯 IPT 耗时。Littrow 下 m 与 1−m 的横向波数平方相同，存在成对接近的谱，内核检查残差、间隔和正交性等，状态码无法区分具体拒绝条件。Nc=15 的 IPT 调用按预期抛出 ArgumentError，未改用低阶或 CPU。TM 的 Nc=5 截断差明显大于同阶计算差。判断截断收敛宜用 Float64 对照，避免把单精度误差混入。全阶只指 Nc=N，未证明物理解对 N 已收敛。

## 命名空间与数值路径

- 根入口用模块存在性检查与 [兼容层](../common/compat.jl) 保护既有绑定。正反两种加载顺序、重复 include、动态模块及无前缀调用通过。相同短名属于最先加载的后端，多后端调用请带 RCWA_Appl 或 RCWA_Metal。未观察到方法覆盖。共用 [全阶包装](../common/full_order.jl) 传 N,N 并保留关键字。
- common 负责参数、模态几何和共享内核，cpu 提供 CPU 解法及网格，apple 和 cuda 保留各自的启动、存储与传播。experimental 的旧路径转接与实验实现分离。Apple 相对路径在独立模块和动态加载下有效。Metal 编译并执行了与 CUDA 共享的 Jacobi 和 IPT。Metal.jl 提示统一内存仍允许标量索引，因此同时核查了内核启动、设备输出和求解器状态。未在 Mac 上运行 MKL、CUDA。
- [CPU 循环](../cpu/grid.jl) 在周期循环内、深度循环前求模态。[设备网格](../common/device_grid.jl) 在切批前一次准备 P 个问题，[Metal 传播](../apple/propagation.jl) 断言模态形状为 (k,P)、(k,k,P)，其中 k=2Nc+1，再按周期索引复用。由调用位置、形状断言及全点对照确认每个周期准备一组模态，非逐深度重复。IPT 被拒绝时同一周期另做 Jacobi。
- Li 使用逆介电常数卷积矩阵 P=RRᵀ，回变换 R⁻ᵀU。严格对称化以 E=LLᵀ、Z=L⁻¹KL 构造 ZᵀZ−LᵀL，回变换 LU。两者及直接乘积路径均先用完整基底回变换再取中心行，计算选定行时仍保留全部内维。Appl TM 单点默认 `:legacy` 保留先截断后还原，配对、网格及 Metal TM 默认 Li，Apple 两个 modes_TM 默认 strict。未改动任何默认值或求解器代码。

## 与 995dd4f 的性能回归

独立目录和独立 Julia 模块，同一进程成对随机交错，3 次预热，21 组。单点首轮每组重复 5 次、独立复测 15 次，扫描每组一批，Metal 每次调用后同步。p=1、f=0.37、d=0.21、nr=1.65、ng=1.1、n₁=1、n₂=1.2、θ=0.11 rad、λ=0.71。单点及扫描 N=40，扫描使用两后端各自的配对接口，λ=0.68–0.74 共 128 点，Nc=5。全阶入口 N=Nc=15。TM 显式 Li。下表为复测，每格为中位数 [p10, p90]，单位 ms。

| 偏振 | 求解 | 任务 | Nc | 旧版 | 新版 | 变化 |
|---|---|---|---:|---:|---:|---:|
| TE | accelerate | single | 1 | 0.1939 [0.1913, 0.1978] | 0.1940 [0.1912, 0.1967] | +0.04% |
| TE | cpu | single | 1 | 0.4652 [0.4576, 0.4803] | 0.4628 [0.4457, 0.4785] | -0.53% |
| TE | jacobi | single | 1 | 1.2857 [1.2806, 1.7402] | 1.2848 [1.2813, 1.6485] | -0.07% |
| TE | ipt | single | 1 | 0.6803 [0.6695, 0.6976] | 0.6829 [0.6678, 0.6964] | +0.39% |
| TE | accelerate | single | 5 | 0.3988 [0.3926, 0.4183] | 0.3963 [0.3924, 0.4167] | -0.62% |
| TE | cpu | single | 5 | 0.6247 [0.6055, 0.6548] | 0.6436 [0.6024, 0.6495] | +3.02% |
| TE | jacobi | single | 5 | 1.5832 [1.5772, 1.6047] | 1.5770 [1.5725, 1.5882] | -0.39% |
| TE | ipt | single | 5 | 0.8845 [0.8779, 0.8938] | 0.8812 [0.8760, 0.9048] | -0.38% |
| TE | accelerate | single | 9 | 0.6181 [0.6170, 0.6219] | 0.6176 [0.6166, 0.6202] | -0.09% |
| TE | cpu | single | 9 | 0.8447 [0.8389, 0.8521] | 0.8474 [0.8434, 0.8520] | +0.32% |
| TE | jacobi | single | 9 | 2.7223 [2.7156, 2.7327] | 2.7243 [2.7177, 2.7299] | +0.07% |
| TE | ipt | single | 9 | 1.2280 [1.2204, 1.2305] | 1.2258 [1.2202, 1.2324] | -0.18% |
| TE | accelerate | full | 15 | 0.0872 [0.0863, 0.0963] | 0.0869 [0.0864, 0.0954] | -0.31% |
| TE | cpu | full | 15 | 0.8863 [0.8796, 0.8946] | 0.8860 [0.8812, 0.8908] | -0.04% |
| TE | jacobi | full | 15 | 1.0991 [1.0916, 1.1237] | 1.1016 [1.0910, 1.1088] | +0.23% |
| TE | accelerate | scan | 5 | 6.3782 [6.3045, 6.4231] | 6.3651 [6.2964, 6.4814] | -0.20% |
| TE | cpu | scan | 5 | 5.5077 [4.7116, 8.0543] | 5.7815 [4.7564, 7.3254] | +4.97% |
| TE | jacobi | scan | 5 | 5.6738 [5.6309, 5.7292] | 5.6654 [5.6023, 5.7127] | -0.15% |
| TE | ipt | scan | 5 | 2.6640 [2.6545, 2.7019] | 2.6717 [2.6563, 2.8081] | +0.29% |
| TM | accelerate | single | 1 | 0.3029 [0.2976, 0.3206] | 0.3030 [0.2986, 0.3111] | +0.02% |
| TM | cpu | single | 1 | 0.6017 [0.5215, 0.7088] | 0.5757 [0.5127, 0.6993] | -4.32% |
| TM | jacobi | single | 1 | 1.6920 [1.6859, 1.6999] | 1.6886 [1.6722, 1.6962] | -0.20% |
| TM | accelerate | single | 5 | 0.5091 [0.5074, 0.5253] | 0.5101 [0.5050, 0.5366] | +0.18% |
| TM | cpu | single | 5 | 0.8664 [0.8212, 1.2914] | 0.9058 [0.8327, 1.1774] | +4.55% |
| TM | jacobi | single | 5 | 2.0550 [2.0499, 2.0615] | 2.0554 [2.0512, 2.0675] | +0.02% |
| TM | accelerate | single | 9 | 0.7224 [0.7195, 0.7517] | 0.7224 [0.7180, 0.7417] | +0.01% |
| TM | cpu | single | 9 | 1.2345 [1.1734, 1.6954] | 1.1802 [1.1684, 1.6369] | -4.39% |
| TM | jacobi | single | 9 | 3.5314 [3.5124, 3.5433] | 3.5301 [3.5144, 3.5499] | -0.04% |
| TM | accelerate | full | 15 | 0.1050 [0.1031, 0.1201] | 0.1048 [0.1032, 0.1214] | -0.22% |
| TM | cpu | full | 15 | 0.8122 [0.7954, 0.8219] | 0.8126 [0.8038, 0.8196] | +0.05% |
| TM | jacobi | full | 15 | 1.1628 [1.1554, 1.1928] | 1.1653 [1.1572, 1.1891] | +0.21% |
| TM | accelerate | scan | 5 | 6.5621 [6.4762, 6.7455] | 6.5621 [6.4828, 6.6907] | +0.00% |
| TM | cpu | scan | 5 | 9.4670 [9.2393, 9.6077] | 9.5089 [9.1924, 9.7799] | +0.44% |
| TM | jacobi | scan | 5 | 7.2287 [7.1944, 7.2841] | 7.2186 [7.1812, 7.2535] | -0.14% |

两轮配置耗时变化率的中位数分别为 −0.076%、−0.018%。复测 34 对 p10–p90 全部重叠。Metal CPU 求特征对的 TE 扫描复测慢 4.97%，首轮慢 0.56%，两轮组内波动都更大。TM 单点 Nc=5 复测慢 4.55%，首轮快 1.17%。共享 CPU 扫描实现与旧文件内容相同，没有足够证据定位稳定退化，未调整算法。两轮每轮 923 条新旧结果完全一致。对独立同阶 Float64 参考，最大 DR/DT 差为 6.74e-6/7.85e-5，最大能量偏差 7.07e-3 出现在 Metal CPU TE 单点 Nc=1，旧版同样存在。

独立检查 N=40 的 TE 矩阵，Nc=1、5、9 三个单点及 Nc=5 的 128 个波长全部通过 IPT 验收。与 Littrow 网格的回退行为不同。

## 验证与复现

[原生测试摘要](results_apple_grid/tests.log)涵盖命名空间 38、全阶包装 36、网格 1,243、Appl 793、Metal 324、动态加载 3。另有快速截断 17 项和 IPT 状态 4 项，共 2,458 项通过。所有命令从仓库根目录运行。

```sh
julia --project=apple -e 'using Pkg; Pkg.instantiate()'
julia --project=apple test/namespaces.jl
julia --project=apple test/full_wrappers.jl
julia --project=apple --threads=auto test/grid.jl
julia --project=apple test/appl.jl
julia --project=apple --threads=auto test/metal.jl
julia test/dynamic_loading.jl
julia --project=apple --threads=auto benchmarks/apple_grid.jl --quick
julia --project=apple --threads=auto benchmarks/apple_grid.jl
base=$(mktemp -d)
git archive 995dd4f | tar -x -C "$base"
julia --project=apple --threads=auto benchmarks/apple_layout.jl "$base"
julia --project=apple --threads=auto benchmarks/apple_layout.jl "$base" --confirm
julia --project=apple --threads=auto benchmarks/apple_truncation.jl
julia --project=apple --threads=auto benchmarks/apple_ipt_status.jl
```

[设备](results_apple_grid/machine.toml) · [环境和哈希](results_apple_grid/environment.toml) · [全阶样本](results_apple_grid/samples.csv) · [分位数](results_apple_grid/summary.csv) · [逐点误差](results_apple_grid/accuracy.csv) · [能量与零级](results_apple_grid/physics.csv) · [快速运行](results_apple_grid/quick/) · [截断计时](results_apple_grid/truncation_samples.csv) · [重构首轮](results_apple_grid/layout/) · [独立复测](results_apple_grid/confirm/)。CSV 时间单位为微秒。
