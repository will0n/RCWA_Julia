# 性能验证

这里保留可复用的基准脚本。完整报告、逐点误差、计时样本和早期实验代码见 [v1.2.1 归档](https://github.com/will0n/SimpleRCWA1D.jl/tree/v1.2.1/benchmarks)。下表摘录该版本的实测结果。不同设备、精度和基线的加速比不能直接比较。

| 问题 | 实测结论 | 详细报告 |
|---|---|---|
| 同阶全谱与通用 ETM 相比如何？ | 8 组 Littrow 算例中，MKL 单线程快 7.96～21.42 倍，总反射率与总透射率最大绝对差 1.47×10⁻¹³。TM 用 `:strict`。 | [第三方对照](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_EXTERNAL_RCWA.md) · [消融](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_BOUNDARY_ABLATION.md) |
| 减少模态是否值得？ | 石英空气光栅 N=40，目标 10⁻⁴。标准标定选择 TE 固定 Nc=4，TM 分段方案在独立网格上比统一方案快 2.34 倍。换参数后需重新验证。 | [离线标定](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_OFFLINE_NC.md) · [截断数据](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/results_external_rcwa/truncation.csv) |
| 包入口是否增加开销？ | 包化后与旧入口的耗时比中位数为 MKL 0.994、CUDA 0.998、Apple 平台 1.000。Windows CUDA 设备分配量相同。 | [Windows](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_WINDOWS_PACKAGE.md) · [Mac](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_APPLE_PACKAGE.md) |
| 如何复查网格和独立求模？ | 网格报告包含线程、分批与内存用量。模态报告包含残差、正交性与归一化。 | [Windows 网格](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_WINDOWS_PR8.md) · [Mac 网格](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_APPLE_PR8.md) · [Windows 模态](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_WINDOWS_PR7.md) · [Mac 模态](https://github.com/will0n/SimpleRCWA1D.jl/blob/v1.2.1/benchmarks/REPORT_APPLE_STANDALONE_MODES.md) |

## 运行当前脚本

从仓库根目录运行。先按 [使用指南](../USAGE.md#包安装与可选后端) 初始化对应环境。每条命令独立启动 Julia。结果默认写入本目录下的 `results_*`，重复运行可能覆盖同名文件。Git 忽略这些目录，请将新结论和复现条件整理成摘要。

| 任务 | 命令 |
|---|---|
| MKL 截断收敛 | `julia --project=windows --threads=1 benchmarks/truncation.jl` |
| 第三方 ETM 和 SRCWA 对照，需 NVIDIA GPU | `julia --project=windows --threads=1 benchmarks/external_rcwa.jl` |
| 正入射和斜入射对照 | `julia --project=windows --threads=1 benchmarks/external_angles.jl` |
| 石英光栅三种标定模式 | `julia --project=windows --threads=16 benchmarks/offline_nc.jl` |
| 读取上一步的三个模型，回测整数网格 | `julia --project=windows --threads=16 benchmarks/offline_nc_grid.jl` |
| Apple 网格冒烟测试，完整运行去掉 `--quick` | `julia --project=apple --threads=auto benchmarks/apple_grid.jl --quick` |

## 跨版本对照

[Windows 驱动](windows_package.jl) 与 [Mac 驱动](apple_package.jl) 需要独立基线目录。用 `git worktree add --detach <基线目录> 3f3f199` 可检出包化前版本。请在临时 Julia 项目中用 `Pkg.develop(path=pwd())` 加载当前代码，再添加对应后端依赖和 ToeplitzMatrices。

- Windows 使用 MKL 和 CUDA，运行 `julia --project=<临时项目> --threads=16 benchmarks/windows_package.jl <基线目录>`。追加 `large` 测大网格，追加 `repeat` 复测首轮异常项，追加 `probe` 检查垃圾回收影响。
- Mac 把基线检出到 `<缓存目录>/base`。先在 apple 环境运行 `benchmarks/apple_package.jl A <缓存目录>` 保存参考数组，再在含 AppleAccelerate 和 Metal 的临时项目运行 `benchmarks/apple_package.jl D <缓存目录>`。完整参数见上方 Mac 报告。

要复现已归档的实验，请在单独目录检出 `v1.2.1`。早期报告中的环境和命令以当时的提交为准，勿直接覆盖已发布数据。
