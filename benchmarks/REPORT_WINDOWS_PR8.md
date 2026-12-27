# Windows PR #8 regression

Windows, i7-13700K, RTX 4070, Julia 1.12.5, CUDA runtime 13.1. Baseline 41a45e1, pre-Mac 6dd565f, candidate 90d9fed. The [assertion log](results_windows_pr8/tests.csv) includes 722 CPU and integration checks, 4,273 each with CUDA.jl 5.11.3 and 6.6.0, and 3,034 grid, boundary and auto checks in a temporary CUDA.jl 6.3.1 project. All 12,302 passed including repeated coverage.

Littrow, p=604…1000, d=304…700 nm, f=0.3, nr=n2=1.457, ng=n1=1, wavelength 632.8 nm, N=40, Nc=3, orders −2…2, TM Li. Pass extracted cpu/common/cuda roots for the two historical commits to [CPU](windows_pr8_cpu.jl) and [GPU](windows_pr8_cuda.jl) in chronological order. Append isolated for CPU baseline repeatability or confirm for GPU follow-up.

## MKL Float64

3961² points, step 0.1, 24 Julia threads. [Complete run](results_windows_pr8/cpu.csv) used a 64² warmup, one default baseline measurement per polarization and three interleaved measurements per newer version. Default BLAS thread setting 16. Elapsed seconds and approximate allocated decimal GB per call including output.

|Mode|main|pre-Mac|candidate|speedup vs main|GB before → after|
|---|---:|---:|---:|---:|---:|
|TE|31.745|2.847|3.007|10.56×|4.79 → 1.57|
|TM|30.894|3.338|3.421|9.03×|6.46 → 3.67|

All default DR and DT matched main exactly. At 24 workers and BLAS=1 the maximum difference vs default main was 7.95e-13. Pre-Mac → candidate times were 2.824 → 2.901 s TE and 3.168 → 3.200 s TM. No CPU implementation changes between those commits. A CUDA 6.3.1 compatibility job overlapped CPU measurements. Small differences are inconclusive.

[First attempt](results_windows_pr8/partial.csv) stopped on a ReadOnlyMemoryError in baseline LAPACK getrs! on the second explicit 24-worker TE call. [Isolated baseline](results_windows_pr8/isolated.csv) passed three runs per polarization with repeatable outputs, medians 3.311 s TE and 3.273 s TM. Its reference is the first isolated trial. Cause unresolved. No such failure observed on candidate.

## CUDA Float32

397² points, step 1, 16 Julia threads, BLAS=1, automatic/default batches, GPU-resident output, explicit synchronization, three warmups and 15 randomized rounds. Median milliseconds. CSV allocations cover host allocations only.

|CUDA.jl|Mode|Solver|main|pre-Mac|candidate|speedup vs main|
|---|---|---|---:|---:|---:|---:|
|5.11.3|TE|cpu|140.29|120.37|120.7|1.16×|
|5.11.3|TE|jacobi|44.35|19.13|19.46|2.28×|
|5.11.3|TE|ipt|33.05|17.47|16.52|2×|
|5.11.3|TE|auto|35.44|16.37|17.71|2×|
|5.11.3|TM|cpu|156.6|148.9|147.32|1.06×|
|5.11.3|TM|jacobi|33.47|20.48|20.39|1.64×|
|5.11.3|TM|auto|32.98|19.47|18.97|1.74×|
|6.6.0|TE|cpu|96.05|83.64|86.61|1.11×|
|6.6.0|TE|jacobi|38.37|18.35|18.22|2.11×|
|6.6.0|TE|ipt|25.44|15.5|17.17|1.48×|
|6.6.0|TE|auto|23.67|16.75|17.79|1.33×|
|6.6.0|TM|cpu|152.09|142.43|147.2|1.03×|
|6.6.0|TM|jacobi|26.16|19.45|18.39|1.42×|
|6.6.0|TM|auto|26.34|18.99|17.95|1.47×|

[CUDA 5](results_windows_pr8/cuda_5.11.3.csv) and [CUDA 6](results_windows_pr8/cuda_6.6.0.csv) both matched pre-Mac exactly. Maximum changes vs main were 1.38e-7 DR and 7.75e-7 DT. Compared with MKL at equal Nc, TE CPU eigensolve had the largest DT gap at 5.31e-4, already present on main. TE Jacobi/IPT and TM Jacobi stayed below 6.60e-6 DT. All-order (−3…3) maximum energy defects reached 8.81e-4 TE and 3.08e-3 TM, comparable to main. These comparisons do not establish convergence in Nc or N.

[61-round follow-up](results_windows_pr8/confirm_6.6.0.csv) found pre-Mac → candidate TE IPT 17.495 → 16.728 ms and auto 17.065 → 16.855 ms. Interquartile ranges overlap. The initial slowdown did not repeat.

[Apple results](REPORT_APPLE_PR8.md) were reviewed, not rerun on Windows. No blocking regression found. Keep material-specific Nc calibration offline.
