# SimpleRCWA1D 1.2.1 在 Mac 上的包化回归

验证 PR #10 的 `1420e80`，基线为 `3f3f199`。Apple M4 Pro（14 核 CPU、20 核 GPU、48 GiB），macOS 26.7.1，Julia 1.13.5，AppleAccelerate 0.5.1，Metal 1.13.0。性能进程使用默认池 14 线程、BLAS 1 线程。未修改生产代码、容差或 Windows 标定数据。

## 安装和扩展

实际从 GitHub 原分支安装，版本 1.2.1。首次安装时包服务器注册表更新遇到 TLS 错误，解析到 DSP 0.8.4、FFTW 1.9.0，后者在 Julia 1.13.5 加载时报 providers.jl 的 `ccall library name` 错误。改用已有 General Git 注册表、关闭包服务器并通过 CLI Git 重试，新临时项目解析到 DSP 0.8.7、FFTW 1.10.0，成功加载。未强制锁定传递依赖。保留[首次失败记录](results_apple_package/initial_failure.csv)和[成功分阶段时间](results_apple_package/install.csv)。重试复用了 depot 缓存，GitHub 安装 3.166 s、核心预编译 0.678 s、扩展预编译 3.391 s。D 独立进程加载 1.617 s，首次 TE N=15 主机 0.877 s、Metal 4.880 s，含编译，不计入稳态。

核心直接依赖 LinearAlgebra 和 ToeplitzMatrices，基础 CPU 使用进程当前 BLAS。弱依赖加载后由扩展提供专用模块，固定命名空间转发给相同求解器。缺失后端抛 ArgumentError。未发现自动安装、方法覆盖、重复初始化、额外设备转换或静默 CPU 回退。可继续单独使用 include。两种加载顺序和重复 using 均通过。

[逐项断言](results_apple_package/tests.csv)共 6618 次通过，含原生 6184、核心 Pkg.test 22、远程安装及本地 develop 各 206（41 + 84 + 81，先加载包时含 3 个测试集外异常断言）。重复环境分别计数。Windows 端提供 Julia 1.12.5 下的 22 + 41 + 41 项通过记录，涵盖 CUDA.jl 5.11.3 和 6.3.1，本机未运行 Windows 后端。

## 稳态中位数

A、B 分别为旧、新 include。C 缓存 backend 返回的模块，D 使用固定命名空间。E 为核心 OpenBLAS，F 为加载 AppleAccelerate 后的核心接口。每列独立进程。CPU Float64，Metal Float32。除特别标明外用 CPU 求模，TM 指定 Li。下表单位 **ms**。

|算例|A|B|C|D|E|F|
|---|---:|---:|---:|---:|---:|---:|
|CPU 全阶 TE N=40|0.841|0.835|0.825|0.823|0.928|–|
|CPU 快速 TM Nc=3|0.413|0.405|0.411|0.411|0.299|–|
|CPU TE 7 模 IPT|0.0398|0.0397|0.0396|0.0392|0.0468|–|
|CPU TE 3961²|2886.19|2897.31|2871.67|2949.53|2741.11|2862.24|
|CPU TM 3961²|3017.72|2929.22|2880.79|2944.38|2585.22|2875.81|
|Metal TE 397² CPU|82.28|83.13|82.62|83.22|–|–|
|Metal TE 397² Jacobi|25.11|24.99|24.98|25.13|–|–|
|Metal TE 397² IPT|20.21|19.99|20.09|20.00|–|–|
|Metal TM 397² CPU|141.63|141.53|141.64|141.62|–|–|
|Metal TM 397² Jacobi|30.16|30.12|30.60|30.15|–|–|

[原始数据](results_apple_package/)中每个字母的 raw 和 summary 以 id 对应，跨进程按 case 对齐。含最短、P25、中位、P75、Julia 分配字节（不代表显存峰值）、设备、形状和精度。TOML 记录加载与首次调用。表中横线表示未列出或不适用。预热 3 次，小算例 21 轮、397² 9 轮、3961² 3 轮。Metal 包含同步，下载验证另计。单点周期 600、深度 500、占空比 0.5、波长 632.8、Littrow；配对扫描固定该角度，波长 610–680 共 128 点。网格周期 604–1000、深度 304–700、步长 1 或 0.1、占空比 0.3、N=40、Nc=3、输出 -2:2、自动分批、CPU 自动 workers。Metal 网格不支持 eigensolver=:auto，已验证显式报错，独立求模另测 :auto。

A–D 各 145 组，D/A 耗时比的中位数为 1.000。首轮相对 A 或 D 相对 C 慢超 5% 的并集 11 组，逆序另起进程复测（小算例 63 轮，397² 15 轮）。仍超线的 Metal TM direct_p、N=40、Nc=9、CPU 求模再测 7 组各 101 次，A/B/C/D 中位分别为 1195/1196/1191/1188 μs，分配均为 1219808 字节。B 首组中位约 2306 μs，后续回落。未复现持续转发退化。

同进程另做 [41 轮交错转发检查](results_apple_package/forward.csv)，7 例推断一致、分配中位数一致，Metal TE 和独立模态两例均未推断到具体类型。通用计时闭包 A–D 各 43/145 组推断为具体类型。跨进程 C/D 有 9 组分配中位数不同，如 3961² TE 分别约 1.665/1.414 GB，B 约 1.916 GB，同一路径也可波动。未证明所有调用零开销。

## 精度与驻留

B/C/D 对 A 的 DR、DT 逐元素最大差均为 0。E 对 A 最大差 2.87e-13、3.06e-12，F 为 4.18e-14、9.89e-13。单点全阶能量偏差最大值 CPU 2.00e-15、Metal 7.88e-7。网格另算全部 -Nc:Nc，Nc=3 的 TM direct_p 最大约 0.006284，两平台均出现，基线同样存在。不能用包化前后一致来保证低阶截断精度。

D 用相同输入提升至 Float64 构建独立物理算子。下表为各算法最大误差，含 TE 正交及 TM 对应加权度量。逐列残差和简并子空间指标见 [D 明细](results_apple_package/D_summary.csv)。

|模态路径|q|μ|相对残差|正交|归一化|
|---|---:|---:|---:|---:|---:|
|Apple CPU|2.39e-13|9.55e-12|1.22e-13|1.52e-14|2.78e-15|
|Metal CPU|1.87e-6|1.56e-4|6.42e-8|2.14e-7|9.30e-8|
|Metal Jacobi|1.55e-5|1.07e-3|1.29e-5|4.38e-6|4.46e-7|
|Metal IPT 七模|3.62e-7|1.69e-6|1.38e-7|1.54e-7|1.28e-7|

Metal 单点、配对、网格均保留 MtlArray，网格为 Float32 三维数组。独立求模 CPU/auto 为主机数组，Jacobi/IPT 为设备数组，保留 81 行。Apple 返回主机数组。[IPT 专项诊断](results_apple_package/ipt.csv)中独立七模通过，强制零迭代触发回退。按独立矩阵统计，网格 397/397 通过，配对扫描 0/128（残差 33、谱界 95），单点 Nc=3/5/9 均遇零分母。后两类走 GPU Jacobi，不能解释为 IPT 纯计算时间。

## 复现

仓库根目录执行，使用新临时目录和已实例化的 apple 项目。安装脚本跟踪 PR 分支，复验历史快照可将 rev 固定到 1420e80。结果会写入本报告的数据目录。

```bash
set -e
export JULIA_LOAD_PATH="@:@stdlib"
tmp=$(mktemp -d)
mkdir "$tmp/base"
git archive 3f3f199 | tar -x -C "$tmp/base"
j() { julia --startup-file=no -t auto "$@"; }
j benchmarks/apple_package_install.jl "$tmp"
for env in remote dev; do
  j --project="$tmp/$env" test/package_backends.jl
  for order in package-first deps-first; do
    j --project="$tmp/$env" test/apple_package.jl "$order"
  done
done
for name in cpu_grid_workers appl metal apple_standalone_modes metal_grid_boundary grid full_wrappers namespaces dynamic_loading; do
  j --project=apple "test/$name.jl"
done
project_for() {
  case "$1" in A|B) echo apple;; E) echo "$tmp/core";; *) echo "$tmp/remote";; esac
}
for v in A B C D E F; do
  j --project="$(project_for "$v")" benchmarks/apple_package.jl "$v" "$tmp"
done
for v in D C B A; do
  j --project="$(project_for "$v")" benchmarks/apple_package.jl "$v" "$tmp" _repeat
done
j --project="$tmp/remote" benchmarks/apple_package_forward.jl
for v in B D A C; do
  j --project="$(project_for "$v")" benchmarks/apple_package_tm_probe.jl "$v" "$tmp/base"
done
```

## 离线工具与发布建议

tools/calibrate_Nc.jl 和 nc/physics.jl 绑定 MKL，calibrate_cuda.jl 和 nc/device.jl 直接使用 CUDA 分配、重排、同步及设备信息。包加载不执行这些脚本。后续可先将物理参考模块参数化，用 Apple Float64 交叉核验，再参考已有 metal_latency.jl 对冻结候选重新测量分组、传播、重排与同步。不能沿用 CUDA 的最优分桶。本轮未移植工具或接入生产入口。

Apple 验证支持进入发布评审。建议发布前在干净 depot 和可更新的 General 上再验安装，检查最终 CI 和评审结果，从合并后的 main 发布。此次仅增加测试、数据与文档，无共享求解器变更，无需专门重跑 Windows 数值回归。
