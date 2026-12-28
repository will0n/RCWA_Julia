# Windows package regression · PR #10

Compared `3f3f199` against `282fd52` on i7-13700K, RTX 4070, Julia 1.12.5, 16 Julia threads, MKL.jl 0.9.1 with one BLAS thread and CUDA.jl 5.11.3. See [Mac results](REPORT_APPLE_PACKAGE.md) for a separate Apple Silicon comparison. The latest commit changed tests and documentation only.

## Method

- [Driver](windows_package.jl) loads archived main CPU/CUDA sources in a separate module, the new package namespaces and cached backend modules in the same process. Same BLAS, GPU and precision. The 3961² test omits the cached backend. These are steady-state timings, excluding installation and compilation.
- From the repository root, extract `git archive 3f3f199 cpu cuda common` to a temporary folder. In a temporary Julia environment develop this checkout, add ToeplitzMatrices, MKL and CUDA 5.11.3 as direct dependencies, then run Julia with 16 threads and the driver followed by the archive root. Run again with a second argument `large` and finally `repeat`. These runs overwrite the corresponding files.
- Positive first-order Littrow. Point tests use p=600, d=500, f=0.5, λ=632.8 nm, indices 1.457/1, n1=1 and n2=1.457. Grid tests use p=604…1000 and d=304…700 nm, f=0.3, N=40, Nc=3 and orders −2…2. TM Li except explicit standalone mode variants. Paired scan uses 128 wavelengths at fixed angle.
- Three warmups followed by random interleaving, 41 small / 11 grid / 3 large measurements. CUDA synchronized before and at the end of each timed region. Results remain on device. Host bytes are Julia allocations per call including output. Device bytes are a separate CUDA.@allocated call. Neither is peak memory. Some first-pass measurements overlapped dependency setup or regression tests. Use the follow-up for all 397² grids and outliers. No holdout-based solver tuning.
- DR/DT comparisons include every returned element. For modes compare q plus independent Float64 physical metrics from the Apple test helper. No elementwise eigenvector comparison. At fixed N and Nc, equality with main does not certify convergence.

## Results

[5,439 passed assertions](results_windows_package/tests.csv), including 22 core, 41 package extensions per CUDA version (5.11.3 and 6.3.1), 163 CUDA reference, 523 MKL, 64 CPU grid, 1,748 CUDA boundary, 1,243 grid, 43 auto, 504 IPT and 1,047 standalone modes. The first attempt to include a legacy script in a package-only environment lacked a direct ToeplitzMatrices dependency. Reran the legacy suites from the documented windows environment. No solver edits or relaxed tolerances.

In a new depot and temporary environment, Pkg.add from GitHub pinned to 282fd52 resolved FFTW 1.10.0, loaded version 1.2.1 and produced R+T ≈ 1 for a TE smoke test. The earlier Apple FFTW 1.9.0 issue was not reproduced on Windows. Registration in General and installation from a future release tag were not tested.

[First pass](results_windows_package/standard.csv) covers 23 MKL and 78 CUDA cases. Median namespace/main ratios 0.994 and 0.998 respectively. [Follow-up](results_windows_package/repeat.csv) covers 26 cases, 101 rounds for small cases and 21 for grids. All 397² grids were remeasured along with discrepancies above 5% against main and slowdowns above 5% against the cached module. CUDA TE auto grid was 7.1% slower in the repeat but only 0.7% slower initially, with overlapping interquartile ranges. Explicit IPT was 6.5% faster on repeat. No stable CUDA slowdown seen.

All measured main ↔ namespace DR/DT and q differences were zero. MKL / CUDA maximum errors vs independent modal references were 1.28e-13 / 1.55e-5 for q, 8.89e-14 / 1.22e-5 for relative residual and 1.10e-13 / 4.89e-6 for orthogonality. First-pass and repeat median host allocation differences across cases were 0 bytes, with absolute per-case differences up to 192 bytes (MKL) and 352 bytes (CUDA). Device allocation differences were 0 bytes. [Large grids](results_windows_package/large.csv) differed by at most 1,536 host bytes.

## Selected measurements

Times in milliseconds. Bytes are per call. Each summary CSV has a matching raw CSV and environment TOML in [results_windows_package](results_windows_package/).

| Case | Run | Main | Namespace | Host bytes before | Host bytes after | Device bytes both |
|---|---|---:|---:|---:|---:|---:|
| mkl_full_40_40_TE_te_cpu | standard | 1.7013 | 1.6408 | 3155407 | 3155423 | 0 |
| mkl_full_40_40_TM_li_cpu | standard | 1.3307 | 1.2984 | 2097414 | 2097414 | 0 |
| mkl_modes_40_7_TE_te_ipt | standard | 0.0721 | 0.0708 | 143089 | 143073 | 0 |
| cuda_full_40_40_TE_te_cpu | standard | 2.0317 | 1.9135 | 90252 | 90428 | 295836 |
| cuda_full_40_40_TM_li_cpu | standard | 1.7918 | 1.7946 | 1361359 | 1361263 | 294224 |
| cuda_fast_40_3_TE_te_ipt | standard | 0.3044 | 0.2980 | 18032 | 18032 | 54396 |
| cuda_fast_40_3_TM_li_jacobi | standard | 1.0978 | 1.0677 | 1051582 | 1051566 | 269708 |
| cuda_modes_40_7_TE_te_ipt | standard | 0.2293 | 0.2249 | 92622 | 92702 | 28656 |
| mkl_grid_40_3_TE_te_cpu | repeat | 49.4390 | 54.8509 | 45262690 | 45262722 | 0 |
| mkl_grid_40_3_TM_li_cpu | repeat | 87.6028 | 111.2084 | 255117769 | 255117577 | 0 |
| cuda_grid_40_3_TE_te_cpu | repeat | 121.8035 | 118.1492 | 28446276 | 28446340 | 27014568 |
| cuda_grid_40_3_TE_te_jacobi | repeat | 17.9678 | 18.3485 | 683029 | 683045 | 27024304 |
| cuda_grid_40_3_TE_te_auto | repeat | 16.1859 | 17.3385 | 672695 | 672695 | 27016156 |
| cuda_grid_40_3_TE_te_ipt | repeat | 17.5664 | 16.4190 | 672695 | 672695 | 27016156 |
| cuda_grid_40_3_TM_li_cpu | repeat | 163.7842 | 164.0375 | 33207883 | 33207835 | 16412636 |
| cuda_grid_40_3_TM_li_jacobi | repeat | 19.5036 | 19.7116 | 1714099 | 1714067 | 27083788 |
| cuda_grid_40_3_TM_li_auto | repeat | 19.1995 | 18.0783 | 1714083 | 1714083 | 27083788 |
| mkl_large_40_3_TE_te_cpu | large | 3249.7407 | 3277.6879 | 1571501390 | 1571500766 | 0 |
| mkl_large_40_3_TM_li_cpu | large | 3424.4402 | 3389.8646 | 3673545773 | 3673547309 | 0 |
| mkl_grid_40_3_TE_te_cpu | probe | 47.7775 | 48.3302 | 45262642 | 45262658 | 0 |
| mkl_grid_40_3_TM_li_cpu | probe | 68.5502 | 69.8465 | 255119017 | 255119017 | 0 |

For MKL 397² TE/TM, ordinary repeat medians increased by 10.9% / 26.9%, while initial changes were +15.1% / −3.3%. The [probe](results_windows_package/probe.csv) used a different shuffle seed, 61 rounds and explicit full GC before each timed call (second argument `probe`). Ratios became 1.012 / 1.019. This does not rule out real-world variability with automatic GC. No consistent allocation increase or numerical regression. The 3961² comparison is based on only three rounds per method.
