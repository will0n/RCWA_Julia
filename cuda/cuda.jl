module RCWA_CUDA
using LinearAlgebra
using CUDA
using MKL

export rcwa_TE, rcwa_TM, fast_rcwa_TE, fast_rcwa_TM, rcwa_TE_grid, rcwa_TM_grid
export fast_rcwa_TE_scan, fast_rcwa_TM_scan, te_scan_matrices, te_scan_modes
export tm_scan_modes, propagate_te_scan, cuda_toeplitz, sqrt_m

include("eigen.jl")
include("../common/cpu_scan.jl")
include("toeplitz.jl")
include("propagation.jl")
include("grid_boundary.jl")
include("te_solver.jl")
include("tm_solver.jl")
include("../common/full_order.jl")
include("../common/device_grid.jl")
end
