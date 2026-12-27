# RCWA eigensolvers and batched propagation

The CUDA backend supports CUDA.jl 5.11.x and later 5.x releases, and
6.3.x and later 6.x releases. The internal `_cublas` binding selects
`CUDA.cuBLAS` when available and falls back to `CUDA.CUBLAS` on 5.x.
Run `julia --startup-file=no --project=. test/cuda_versions.jl` from the
repository root on a GPU host to check 5.11.3 and 6.3.1 in separate processes.

## Opt-in automatic eigensolver

Use `eigensolver=:auto` on scalar, paired or grid calls, or `backend=:auto`
on scan and mode helpers. The default remains `:cpu` (MKL). Above N=40
both polarizations use MKL. Through N=40 TM uses GPU Jacobi. TE uses IPT
for N≥2 and Nc≤3, and also for N=40 with Nc=4…9. Remaining TE cases use
Jacobi. Rejected IPT points still fall back to GPU Jacobi. Explicit choices,
TE callbacks and supplied modes keep their existing behaviour. Selection
is independent of the scalar boundary solver and TM factorization.
See [the TE/TM grid comparison](../benchmarks/REPORT_CUDA_AUTO_GRID.md).

## Period–depth boundary solver

For `0 ≤ Nc ≤ 15`, `rcwa_TE_grid` and `rcwa_TM_grid` automatically use
[a fused shared-memory kernel](grid_boundary.jl). Each block solves one
augmented system with warp pivoting and tiled elimination. Scratch arrays
are reused within the call and status is checked once per grid. Other grid
sizes and paired scans retain the cuBLAS path.
The default `batch_size=:auto` bounds propagation workspace using the grid
size and retained order count. Positive integers override the chosen limit.
See the [397×397 comparison](../benchmarks/REPORT_GRID397.md) and
[GPU plotting guidance](../USAGE.md#gpu-数组绘图与批量下载).

Scalar TE and TM calls default to `boundary=:auto`. For `0 ≤ Nc ≤ 15`
one block computes the modal factors, solves the system using the same
shared-memory kernel and returns device vectors. Larger systems use cuBLAS.
Use `boundary=:cublas` to force the previous path or `boundary=:tiled`
to require the shared-memory solver. See [single-point benchmarks](../benchmarks/REPORT_SINGLE_POINT.md).

## TM modes and reciprocal permittivity

```julia
include("rcwa_CUDA.jl")
params = (1f0, .37f0, .21f0, 1.65f0, 1.1f0, 1f0, 1.2f0)
DR, DT = fast_rcwa_TM(params..., .71f0, .11f0, 40, 5)
wave = collect(range(.68f0,.74f0;length=128))
angle = fill(.11f0,128)
R, T = fast_rcwa_TM(params..., wave, angle, 40, 5;
                    eigensolver=:jacobi, factorization=:li)
```

The default TM factorization is `:li` for full-order `rcwa_TM`,
`fast_rcwa_TM`, scans and mode calculations. The default `:cpu` eigensolver
uses MKL. The `:jacobi` option accepts
`N ≤ 40`. Use `workers` to parallelize MKL over scan points, with a
default of one worker. `fast_rcwa_TM_scan` accepts the same paired vectors
and uses the keyword `backend` for the eigensolver. Scalar outputs are
GPU vectors. Scan outputs are GPU matrices with one column per point.
The public orders N and Nc accept Julia integers. Physical inputs are
Float32, with real, positive indices and fixed geometry across the scan.

Let E and P denote the finite Toeplitz matrices of permittivity and
reciprocal permittivity. Let K be the diagonal transverse wave vector.

| factorization | TM operator | Modal field before multiplying by q |
|---|---|---|
| `:strict` (previous default) | E(K E⁻¹ K − I) | E_c⁻¹ W_c |
| `:li` (default) | P⁻¹(K E⁻¹ K − I) | P_c W_c |
| `:direct_p` | E(K P K − I) | E_c⁻¹ W_c |

The Li option follows [Li (1996), Eqs. 3–4](https://doi.org/10.1364/JOSAA.13.001870).
The subscript c denotes the retained physical rows or the matching principal
material block. For finite truncation P generally differs from E⁻¹.
Use `:strict` to reproduce the previous default and earlier CUDA results. The direct product
option is provided to isolate the effect of changing the Fourier products.

For GPU Jacobi, the shared material setup runs once on the CPU in Float64.
The symmetric matrices are assembled on the GPU from four coefficient
matrices, then diagonalized in Float32. Jacobi starts from the selected
rows of the physical change of basis. When all rows exceed the shared
memory budget, groups of rows are accumulated in separate launches.
The CPU path uses a Float64 symmetric partial eigensolve. Both paths pass
Float32 modes to the common ComplexF32 GPU boundary solver.
See [TM measurements and convergence](../benchmarks/REPORT_TM.md).

## Adaptive IPT with GPU Jacobi fallback

`rcwa_CUDA.jl` loads the `SmallTEEigen` module. The original MKL path is
the default. Select IPT for a single point or a batch as follows.

```julia
include("rcwa_CUDA.jl")
args = (1f0, .37f0, .21f0, 1.65f0, 1.1f0, 1f0, 1.2f0)
DR, DT = fast_rcwa_TE(args..., .71f0, .11f0, Int32(40), Int32(5); eigensolver=:ipt)

wave = collect(range(.68f0, .74f0; length=128))
angle = fill(.11f0, length(wave))
R, T = fast_rcwa_TE_scan(args..., wave, angle, 40, 5; backend=:ipt)

# Inspect which points used the fallback for an already assembled batch.
A = te_scan_matrices(1f0, .37f0, 1.65f0, 1.1f0, 1f0, wave, angle, 40)
values, W, flags = SmallTEEigen.ipt_batch(A, 11, 36:46; return_status=true)
fallback_points = findall(==(1), flags)
```

Supply finite, real symmetric Float32 matrices. The supported orders are
`2 ≤ N ≤ 40`, `0 ≤ Nc ≤ min(9,N)`. The low-level functions `ipt` and
`ipt_batch` take odd matrix dimensions `n=2N+1`, odd mode counts `k=2Nc+1`,
and any nonempty contiguous range of eigenvector rows. For a single matrix
use `SmallTEEigen.ipt(A_gpu, k, rows)`. Set `maxiter=0` to force Jacobi.

Each CUDA block checks the central diagonal and its two neighbours. At
first-order Littrow incidence it adds a partner and rotates an even block
around order +½ or −½. Other points use an odd block around zero. For
`c=max(7,k)<n`, the even width is `min(n-1,c+5,20)` and the odd width is
one less. Small matrices (n ≤ 7), full spectra and `adaptive=false` keep
the original 5×5 rotation. The rotation includes the couplings to other rows.
For N=40 and Nc=3 at positive Littrow, orders −5 through +6 are rotated
and eight candidates are tested for seven outputs.
It selects the smallest diagonal entries as anchors. The solver uses at
least seven candidates when available to separate the lowest modes from
nearby harmonics in the spectral check. Only the requested k are returned.
For the transformed diagonal D and off-diagonal B, each of the 12 default
updates computes H = BX. Column a keeps its anchor component X[h,a] = 1
and sets the other components to H[i,a] / (D[h] - D[i] + H[h,a]).

After rotation back to the original basis, IPT checks absolute residuals
against the input matrix, the Frobenius norm of the Gram error and separation
of the residual intervals. A Gershgorin lower bound on the complementary
principal submatrix, combined with interlacing, helps detect missing low
modes. These are conservative Float32 checks. A rejection can occur even
when the eigenvectors are accurate. A second kernel only recomputes rejected
points, using the original matrix and GPU Jacobi. For full vectors that exceed
the Jacobi shared memory budget, it accumulates groups of rows separately.
The host reads one Int32 per point after the kernels finish. Nonfinite input
or failed Jacobi raises an exception. Flags are 0 for IPT and 1 for Jacobi.

Run `julia test/ipt.jl` and `julia --threads=16 benchmarks/ipt.jl`.
The benchmark supports a short `--quick` run in a temporary directory.
See [original measurements](../benchmarks/REPORT_IPT.md) and the
[adaptive Littrow benchmark](../benchmarks/REPORT_CUDA_LITTROW_IPT.md).

For diagnostics, append a per-point reason and a count per observed reason.
This uses the existing status transfer. Each rejected point contributes
once, with the first failing check in the order shown below.

```julia
values, W, flags, stats = SmallTEEigen.ipt_batch(A, 11, 36:46;
    return_status=true, return_stats=true)
@show stats.counts stats.reasons
```

`:accepted` denotes success and `:disabled` a forced fallback. The checks
are `:preconditioner`, `:zero_denominator`, `:nonfinite`, `:residual`,
`:separation`, `:orthogonality` and `:spectral_bound`. Invalid input or
failed Jacobi still throws. The same keywords work with `ipt`.

## Direct Jacobi

`cuda/eigen.jl` implements a real Float32 symmetric Jacobi eigensolver in
CUDA.jl. It is an opt-in backend; MKL remains the default.
TM uses the transformed batch interface after symmetric reduction.

For N=40 the original eigenproblem is 81 by 81. The solver diagonalizes that
whole matrix, selects the k=2Nc+1 smallest **algebraic** eigenvalues, and
accumulates only the requested rows of the eigenvectors. It does not replace
the original eigenproblem with a cropped matrix.

```julia
include("rcwa_CUDA.jl")

args = (1f0, .37f0, .21f0, 1.65f0, 1.1f0, 1f0, 1.2f0,
        .71f0, .11f0, Int32(40), Int32(9))
DR, DT = fast_rcwa_TE(args...; eigensolver=SmallTEEigen.jacobi)

# Original MKL path:
DR_cpu_modes, DT_cpu_modes = fast_rcwa_TE(args...)
```

The callback contract is `(A_gpu, k, rows) -> (values, vectors[rows,:])`.
Both results may reside on the CPU or GPU. The checked Jacobi interface
returns GPU arrays and raises an error on nonconvergence, rather than
silently using an unfinished decomposition.

For repeated decompositions of an already assembled matrix:

```julia
ws = SmallTEEigen.JacobiWorkspace(81, 19, 32:50)
values, vectors = SmallTEEigen.jacobi!(ws, A_gpu)
SmallTEEigen.check_convergence(ws) # required before trusting the outputs
```

`jacobi!` is asynchronous. Workspace outputs are overwritten by the next
call; a workspace must not be shared across concurrent calls. Its `info`
array contains the convergence status and number of sweeps. The allocating
`jacobi` function includes the host convergence check.

Implementation details:

- One block; default 256 threads. Round-robin disjoint rotations cover all
  column pairs in a sweep, with a dummy index for odd matrix sizes.
- Each thread owns a disjoint 2 by 2 tile and its transpose. Fused left/right
  updates preserve symmetry and avoid a separate intermediate matrix pass.
- The requested eigenvector rows start as a row-selection matrix and are
  multiplied by every rotation. Matrix storage is shared; indices are Int32.
- An absolute off-diagonal tolerance of 1e-7 and a maximum of 30 sweeps are
  used. This tolerance is not a guarantee of the eigenvalue's forward error;
  tests also check low eigenvalues, eigenpair residuals, and RCWA outputs.
- Supports matrix side 1 through 81, with requested row count constrained by
  48 KiB static shared memory. At 81 by 81, all 81 eigenvector rows do not fit;
  validation reconstructs them in chunks. This is not a general N<100 solver.
- Inputs must be finite, symmetric Float32 matrices in the tested RCWA scale
  range. Input matrices are preserved. General nonsymmetric, complex, and
  extreme-scale matrices are outside this experiment.

Run from the repository root in the Julia environment containing CUDA and MKL:

```text
julia test/small_eigen.jl
julia benchmarks/small_eigen.jl
julia benchmarks/small_eigen.jl --confirm
```

The test command includes the existing RCWA regression suite. The benchmark
records individual synchronized wall-time samples, summaries and environment
metadata under `benchmarks/results_small_eigen*`. `--confirm` uses 10 calls
per sample, synchronizing every GPU call. `benchmarks/tune_small_eigen.jl`
prints kernel resource usage and CUDA event timings for 128/256 threads.

See [the measured report](../benchmarks/REPORT_SMALL_EIGEN.md) before enabling
the Jacobi backend in a performance-sensitive workflow.

## Follow-up experiments: compact schedule and partial spectrum

The compact schedule visits only the 820 active off-diagonal tiles for an
81 by 81 matrix. The original schedule remains available as the default
experimental Jacobi setting for direct comparison. The two schedules produce
bitwise-identical results in the tested cases.

```julia
compact_solver(A, k, rows) = SmallTEEigen.jacobi(A, k, rows; compact=true)
DR, DT = fast_rcwa_TE(args...; eigensolver=compact_solver)

# For repeated decompositions, construct the task table only once:
ws = SmallTEEigen.JacobiWorkspace(81, 19, 32:50; compact=true)
SmallTEEigen.jacobi!(ws, A_gpu)
SmallTEEigen.check_convergence(ws)
```

`experimental/partial_eigen.jl` adds cuSOLVER `syevdx` and a GPU-only restarted block
Davidson-style prototype. Load it after `rcwa_CUDA.jl`:

```julia
include("experimental/partial_eigen.jl")

# cuSOLVER subset eigensolver; full input is still reduced internally:
DR, DT = fast_rcwa_TE(args...; eigensolver=PartialTEEigen.syevdx)

# The Davidson prototype supports k<=11 (Nc<=5), not the Nc=9 args above:
args5 = (args[1:10]..., Int32(5))
DR, DT = fast_rcwa_TE(args5...; eigensolver=PartialTEEigen.davidson)
```

Davidson retains s=k+2 vectors, expands the search space to 2s with diagonally
preconditioned residuals, and performs the projected eigensolve using the
custom CUDA Jacobi routine. Everything runs inside one block, including
CGS2 reorthogonalization and the final explicit residual check against the
original matrix. Each call starts from the lowest diagonal coordinates plus
a small deterministic dense seed by default. The optional continuation path
described below can reuse a previous eigenspace.

The prototype supports `1<=k<=11` and `2(k+2)<=n<=81`. Its convergence gate
is a maximum full-space vector residual of 2e-5, with 40 iterations allowed.
Retained vectors must also be reorthogonalized: omitting that step caused
Float32 drift and failure to converge in an exploratory test.

This is an experimental TE-specific start/preconditioner. A small residual
alone does not prove that an iterative solver found the globally smallest
eigenvalues; tests additionally compare the selected spectrum to Float64
references. No automatic CPU/GPU backend switching is enabled. Checked
interfaces throw on nonconvergence; reuse interfaces require the caller to
check their workspace status before trusting outputs.

```text
julia test/partial_eigen.jl
julia benchmarks/partial_eigen.jl
julia benchmarks/partial_eigen.jl --confirm
```

These benchmarks preserve the earlier results and write separate
`results_partial_eigen*` directories. They distinguish solver reuse,
allocating/checked calls, RCWA total times, and explicit accuracy gates.
See [the follow-up results](../benchmarks/REPORT_PARTIAL_EIGEN.md).

## Parameter scans: batched Jacobi and Davidson continuation

`batched_jacobi.jl` is loaded by `cuda/eigen.jl`. It uses one independent
CUDA block per matrix, sharing the compact tile schedule across the batch.
Input layout is `n × n × batch`; output layouts are `k × batch` and
`length(rows) × k × batch`. The workspace has separate status and output
storage for every point. It preserves the input and never mixes matrices.

```julia
ws = SmallTEEigen.BatchJacobiWorkspace(81, 19, 32:50, size(A_batch, 3))
values, vectors = SmallTEEigen.jacobi_batch!(ws, A_batch)
SmallTEEigen.check_batch_convergence(ws) # one transfer checks every point
```

The checked allocating alternative is `jacobi_batch(A_batch, k, rows)`.
The same matrix-size, row-count, symmetry and precision restrictions apply
as in the single-matrix experiment. A batch improves throughput by running
independent matrices concurrently; its time divided by batch size is not
the latency of a single isolated eigensolve.

Davidson can instead reuse full `n × (k+2)` Ritz vectors from the previous
point. It augments them with fresh low-diagonal directions and performs CGS2
again. The scan executes one kernel per point in stream order, not one
concurrent block per point. Warm continuation therefore remains sequential.

```julia
ws = PartialTEEigen.DavidsonScanWorkspace(81, 11, size(A_batch, 3))
PartialTEEigen.davidson_scan!(ws, A_batch; warm=true, restart_interval=16)
info = PartialTEEigen.check_davidson_scan(ws)
# info rows: status, iteration count, whether a valid warm seed was used
```

Every scan resets history, starts cold at point 1, and starts cold again at
points 17, 33, etc. A failed solve invalidates its seed, so the next point
starts cold. Failed output points cause the checked interface to throw;
they are not silently replaced or accepted. For manually ordered individual
calls, use `davidson!(ws, A; warm_start=true)` and `reset_davidson!(ws)` when
starting a new sweep. Workspaces must not be shared across concurrent calls.
Warm starts and periodic restarts are heuristics, not a proof that all
globally lowest modes were found. Validate new parameter regimes against a
trusted lowest-spectrum reference. The prototype still supports only k<=11.

## Batched TE boundary solve and propagation

`rcwa_CUDA.jl` includes `cuda/te_solver.jl`, the MKL worker implementation and the
GPU propagation kernels. The scalar API returns two GPU vectors. The vector
API takes paired wavelengths and angles and returns two GPU matrices.

```julia
include("rcwa_CUDA.jl")

wavelengths = collect(range(.68f0, .74f0; length=128))
angles = fill(.11f0, length(wavelengths))
args = (1f0, .37f0, .21f0, 1.65f0, 1.1f0, 1f0, 1.2f0)
DR, DT = fast_rcwa_TE(args..., wavelengths, angles, 40, 5)
DR_ipt, DT_ipt = fast_rcwa_TE(args..., wavelengths, angles, 40, 5; eigensolver=:ipt)
DR_j, DT_j = fast_rcwa_TE_scan(args..., wavelengths, angles, 40, 5; backend=:jacobi)
# DR and DT: (2Nc+1) × number of points, on the GPU.
```

The default eigensolver is `:cpu` (MKL). To enable the optional
`:davidson_cold` and `:davidson_warm` backends, also load
`include("experimental/partial_eigen.jl")`. Precomputed `modes=(values, vectors)`
override eigensolver selection. For k = 2Nc+1 and B scan points, their shapes
are k×B and k×k×B. They must correspond to the same paired inputs.

The device constructs the admittances, propagation factors and all four
boundary blocks. Each point has a complex 2k×2k system with one right-hand
side. CUDA.jl calls cuBLAS batched LU with partial pivoting. A CUDA.jl
kernel applies row swaps and solves both triangular systems with one
block per point. A final kernel combines modal coefficients and computes
DR and DT directly. Only the per-point status codes return to the host
for error checking. A singular system or nonfinite efficiency raises an
error with the point index. Intermediate storage includes the 2k×2k×B
ComplexF32 array, so very large scans may need to be split into batches.

See [propagation benchmarks](../benchmarks/REPORT_PROPAGATION.md) for the
same-mode and complete RCWA comparisons against the pointwise implementation.

CPU batching uses independent Julia tasks and reusable task-local matrix
buffers. Start Julia with `--threads=16` for the comparison. Set BLAS threads
outside concurrent tasks, typically `BLAS.set_num_threads(1)` with
`workers=8` or `workers=16`. The scan functions do not alter this global
setting. CPU comparison timings include bulk downloads/uploads when GPU
input/output is required.

```text
julia --threads=16 test/scan_eigen.jl
julia test/partial_eigen.jl
julia --threads=16 benchmarks/scan_eigen.jl
julia --threads=16 benchmarks/scan_eigen.jl --confirm
```

See [the scan measurements](../benchmarks/REPORT_SCAN_EIGEN.md) for accuracy,
whole-sweep timing, CPU threading comparisons, and remaining limitations.
