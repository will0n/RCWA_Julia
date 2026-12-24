module RCWA_MKL
using LinearAlgebra
using ToeplitzMatrices: SymmetricToeplitz
using MKL

export rcwa_TE, rcwa_TM, fast_rcwa_TE, fast_rcwa_TM, rcwa_TE_grid, rcwa_TM_grid
export modes_TE, modes_TM, sqrt_m, xcorr_centered

const _TM_MODE_DEFAULT = :li
include("../common/tm_geometry.jl")
include("modes.jl")
include("te_solver.jl")
include("ipt.jl")
include("tm_solver.jl")
include("grid.jl")
include("../common/full_order.jl")
end
