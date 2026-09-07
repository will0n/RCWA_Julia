# Small TE eigensolver experiment

`small_eigen.jl` implements a real Float32 symmetric Jacobi eigensolver in
CUDA.jl. It is an experimental, opt-in backend; MKL remains the default.
TM is not supported by this symmetric solver.

For N=40 the original eigenproblem is 81 by 81. The solver diagonalizes that
whole matrix, selects the k=2Nc+1 smallest **algebraic** eigenvalues, and
accumulates only the requested rows of the eigenvectors. It does not replace
the original eigenproblem with a cropped matrix.

```julia
include("rcwa_CUDA.jl")
include("experimental/small_eigen.jl")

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
the experimental backend in a performance-sensitive workflow.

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

`partial_eigen.jl` adds cuSOLVER `syevdx` and a GPU-only restarted block
Davidson-style prototype. Load it after `small_eigen.jl`:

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

`batched_jacobi.jl` is loaded by `small_eigen.jl`. It uses one independent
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

`te_scan.jl` connects both experiments to complete TE wavelength/angle scans:

```julia
include("rcwa_CUDA.jl")
include("experimental/small_eigen.jl")
include("experimental/partial_eigen.jl")
include("experimental/cpu_scan.jl")
include("experimental/te_scan.jl")

wavelengths = collect(range(.68f0, .74f0; length=128))
angles = fill(.11f0, length(wavelengths))
DR, DT = fast_rcwa_TE_scan(1f0, .37f0, .21f0, 1.65f0, 1.1f0,
    1f0, 1.2f0, wavelengths, angles, 40, 9; backend=:jacobi)
# DR and DT: (2Nc+1) × number of points, on the GPU.
```

Other backends are `:cpu` (the scan default), `:davidson_cold`, and
`:davidson_warm`. Wavelength and angle vectors contain paired points, not
a Cartesian product. Other physical parameters are fixed for the sweep.
The wrapper assembles matrices on the GPU, checks all point statuses, then
performs existing RCWA propagation for each point. Propagation is not yet
batched. `fast_rcwa_TE(...; modes=(values, vectors))` permits precomputed
lowest eigenvalues and the selected central rows; callers must ensure that
these modes belong to the same physical parameters. The ordinary call
without `modes` still uses the original MKL path.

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
