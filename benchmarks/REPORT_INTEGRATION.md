# PR #3 公共代码整合与 Windows 对照

对照为 main 的 `6390e0a` 与本地整合分支。整合分支由 PR #3 的 `474af81` 和该 main 合并而成。基线已包含 MKL 的 Li 默认值和物理基截断。本实验检验提取公共实现后是否发生回归，不能用于估算此前从旧版算法迁移至 Li 的收益。

## 架构审查与冲突处理

- PR 的 `common/cpu_solver.jl` 把旧 MKL 的直接 P 算子与变换基截断作为通用 TM 逻辑。直接保留将撤销主分支已经验证的修正。现将该逻辑隔离到 `apple/legacy_tm.jl`，仅用于原 Apple 标量兼容路径。共享的 TE 求解器保留后端特征分解钩子。
- `common/cpu_modes.jl` 负责单点 TM 模态计算。严格、Li 和直接 P 三种路径先做完整物理回变换再选取中心行。MKL 默认使用 Li，保留 Float64 衍射效率和 vᵀPv=1 的模态归一化。Apple 的模式函数保持原严格默认，AppleAccelerate 标量与批量默认分别为 legacy 和 Li。
- `common/tm_geometry.jl` 提供卷积矩阵和扫描几何系数。CPU 单点用直接三角求解，批量用波矢的二次式。两者共享材料卷积构造，避免每次标量调用都计算批量扫描系数。
- CUDA 与 Metal 共用 Jacobi 旋转和 IPT 迭代，线程编号、屏障和缓存由后端包装。CUDA 使用块内共享存储，Metal 可使用设备上的临时矩阵。动态模块加载测试覆盖了缺少模块局部 include 的情形。
- `test/mkl.jl` 连接到共享 CPU 测试，并选择 MKL 默认值及相应的独立参考。Apple 旧截断的对照只用于 Apple 标量兼容路径。

## 验证范围

在 Windows、Julia 1.12.5、CUDA.jl 5.11.3 和 RTX 4070 上运行。MKL 523 项，CUDA 联合回归 4,052 项，部分谱 1,111 项，MKL 与 CUDA 交叉验证 48 项，动态加载 3 项均通过。不同测试入口有重复检查。未在 macOS 上执行 AppleAccelerate 或 Metal 测试，仍需在 Apple 设备上复核。[测试摘要](results_integration/tests.log)

## 复现

从仓库根目录执行，要求本地存在基线 Git 对象。用独立目录加载旧版，避免解析到新代码的相对路径。

```powershell
$base = Join-Path $env:TEMP "rcwa-base-6390e0a"
New-Item -ItemType Directory -Path $base
git archive --format=zip -o "$base\base.zip" 6390e0a
Expand-Archive -LiteralPath "$base\base.zip" -DestinationPath $base
julia --project=. --threads=16 benchmarks/integration.jl $base
julia --project=. --threads=16 benchmarks/integration.jl $base --confirm
```

四个 Julia 模块分别从真实路径加载整合前后的 MKL 和 CUDA。固定 N=40、p=1、f=0.37、d=0.21、nr=1.65、ng=1.1、n1=1、n2=1.2、θ=0.11 rad。单点 λ=0.71，128 点波长扫描覆盖 0.68–0.74。MKL 使用 Float64 和单线程 BLAS 逐点循环，CUDA 使用 Float32 配对批量入口，CPU 特征求解使用 16 个 Julia 工作线程。每项测量包含边界求解和传播，输出保留在对应设备。CUDA 调用前后同步，预热和测量前的 GC 不计入时间。首轮预热 3 次，随机交错 11 组，独立复测预热 3 次、交错 31 组，每组单点取 5 次平均，扫描仍计整批。GPU 未锁频。

## 速度复测

单位为 ms，扫描按整批计算。变化量为整合后与整合前的耗时比减一，负数表示耗时下降。MKL TM 的 default 对应 Li，CUDA 中 cpu 表示用 MKL 求特征对，边界和传播仍在 GPU。每一行只在相同方法间比较。

| 入口 | 后端或离散 | Nc | 点数 | 整合前 | 整合后 | 耗时变化 |
|---|---|---:|---:|---:|---:|---:|
| MKL TE | default | 1 | 1 | 0.2336 | 0.2332 | -0.2% |
| CUDA TE | cpu | 1 | 1 | 0.3834 | 0.3765 | -1.8% |
| CUDA TE | jacobi | 1 | 1 | 0.5496 | 0.5447 | -0.9% |
| CUDA TE | ipt | 1 | 1 | 0.2728 | 0.2734 | 0.2% |
| MKL TE | default | 5 | 1 | 0.3829 | 0.3840 | 0.3% |
| CUDA TE | cpu | 5 | 1 | 0.4814 | 0.5218 | 8.4% |
| CUDA TE | jacobi | 5 | 1 | 0.6088 | 0.6085 | 0.0% |
| CUDA TE | ipt | 5 | 1 | 0.3301 | 0.3264 | -1.1% |
| MKL TE | default | 9 | 1 | 0.5419 | 0.5526 | 2.0% |
| CUDA TE | cpu | 9 | 1 | 0.6382 | 0.6625 | 3.8% |
| CUDA TE | jacobi | 9 | 1 | 0.7200 | 0.7233 | 0.5% |
| CUDA TE | ipt | 9 | 1 | 0.4198 | 0.4209 | 0.3% |
| MKL TE | default | 5 | 128 | 52.2012 | 51.6850 | -1.0% |
| CUDA TE | cpu | 5 | 128 | 4.9128 | 5.1252 | 4.3% |
| CUDA TE | jacobi | 5 | 128 | 0.8657 | 0.8401 | -3.0% |
| CUDA TE | ipt | 5 | 128 | 0.5779 | 0.5963 | 3.2% |
| MKL TM | default | 1 | 1 | 0.3237 | 0.3374 | 4.2% |
| MKL TM | strict | 1 | 1 | 0.3018 | 0.2993 | -0.8% |
| MKL TM | direct_p | 1 | 1 | 0.3026 | 0.2977 | -1.6% |
| CUDA TM | cpu | 1 | 1 | 0.6926 | 0.6966 | 0.6% |
| CUDA TM | jacobi | 1 | 1 | 0.8941 | 0.9141 | 2.2% |
| MKL TM | default | 5 | 1 | 0.5110 | 0.5181 | 1.4% |
| MKL TM | strict | 5 | 1 | 0.4726 | 0.4840 | 2.4% |
| MKL TM | direct_p | 5 | 1 | 0.4694 | 0.4658 | -0.8% |
| CUDA TM | cpu | 5 | 1 | 0.9063 | 0.9221 | 1.7% |
| CUDA TM | jacobi | 5 | 1 | 1.0015 | 1.0402 | 3.9% |
| MKL TM | default | 9 | 1 | 0.6696 | 0.6467 | -3.4% |
| MKL TM | strict | 9 | 1 | 0.6229 | 0.6236 | 0.1% |
| MKL TM | direct_p | 9 | 1 | 0.6248 | 0.6141 | -1.7% |
| CUDA TM | cpu | 9 | 1 | 1.1048 | 1.1174 | 1.1% |
| CUDA TM | jacobi | 9 | 1 | 1.0962 | 1.1474 | 4.7% |
| MKL TM | default | 5 | 128 | 69.5890 | 68.9412 | -0.9% |
| MKL TM | strict | 5 | 128 | 63.7870 | 64.4660 | 1.1% |
| MKL TM | direct_p | 5 | 128 | 63.1797 | 63.3834 | 0.3% |
| CUDA TM | cpu | 5 | 128 | 7.7412 | 8.3358 | 7.7% |
| CUDA TM | jacobi | 5 | 128 | 1.4142 | 1.3909 | -1.6% |

所有 36 对复测的 p10–p90 区间均有重叠。Nc=5 的 128 点扫描中，CUDA 使用 MKL 的 TM 耗时中位数增加 7.7%，p10–p90 从 7.008–8.639 ms 变为 7.083–8.864 ms。首轮同一项变化为 +0.3%。CUDA 使用 MKL 的 TE 单点复测增加 8.4%。这两项值得关注，目前没有足够证据判定为稳定退化。此次公共架构整合没有显示稳定的普遍加速。

## 精度

两轮各 1,179 条记录，逐点比较相同后端、相同输入、相同 Nc 的整合前后输出。DR 和 DT 最大绝对差均为零。下表是复测中各方法与相同截断的独立 Float64 参考的最大绝对差，按全部保留级次统计。CUDA 输入转为 Float64 后再计算参考。该检查不评价改变 Nc 或傅里叶阶数带来的物理离散误差。

| 入口 | DR | DT |
|---|---:|---:|
| MKL TE | 0 | 0 |
| MKL TM Li | 9.11e-15 | 8.78e-14 |
| MKL TM strict | 5.05e-15 | 7.03e-14 |
| MKL TM direct_p | 6.05e-15 | 6.23e-14 |
| CUDA TE CPU | 2.98e-6 | 4.06e-5 |
| CUDA TE Jacobi | 6.37e-8 | 1.20e-6 |
| CUDA TE IPT | 3.62e-8 | 9.64e-7 |
| CUDA TM CPU | 9.13e-8 | 8.14e-7 |
| CUDA TM Jacobi | 1.46e-7 | 1.64e-6 |

[首轮汇总](results_integration/summary.csv) · [复测汇总](results_integration_confirm/summary.csv) · [原始计时](results_integration_confirm/samples.csv) · [误差明细](results_integration_confirm/accuracy.csv) · [环境与源码哈希](results_integration_confirm/environment.toml)
