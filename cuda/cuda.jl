module RCWA_CUDA
using LinearAlgebra
using CUDA
using MKL

# CUDA.jl 6 renamed the library and deprecated the uppercase binding.
const _cublas = isdefined(CUDA, :cuBLAS) ? CUDA.cuBLAS : CUDA.CUBLAS

export rcwa_TE, rcwa_TM, fast_rcwa_TE, fast_rcwa_TM, rcwa_TE_grid, rcwa_TM_grid
export fast_rcwa_TE_scan, fast_rcwa_TM_scan, te_scan_matrices, te_scan_modes
export tm_scan_modes, propagate_te_scan, cuda_toeplitz, sqrt_m
export modes_TE, modes_TM

# Resolve only explicit :auto requests. Leave callbacks and defaults alone.
function _select_eigensolver(solver, pol, N, Nc)
    solver === :auto || return solver
    N > 40 && return :cpu
    if pol === :TE && N >= 2 && Nc <= 9 && (Nc <= 3 || N == 40)
        return :ipt
    end
    return :jacobi
end

include("eigen.jl")
include("../common/cpu_scan.jl")
include("toeplitz.jl")
include("propagation.jl")
include("grid_boundary.jl")
include("te_solver.jl")
include("tm_solver.jl")
include("modes.jl")
include("../common/full_order.jl")
include("../common/device_grid.jl")
end
