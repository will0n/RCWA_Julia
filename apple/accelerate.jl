module RCWA_Appl
export rcwa_TE, rcwa_TM, fast_rcwa_TE, fast_rcwa_TM, modes_TE, modes_TM, sqrt_m, xcorr_centered, rcwa_TE_grid, rcwa_TM_grid
using LinearAlgebra
using ToeplitzMatrices: SymmetricToeplitz
using AppleAccelerate

# Keep the legacy Apple scalar discretization separate from the MKL default.
module ApplScalar
using LinearAlgebra
using ToeplitzMatrices: SymmetricToeplitz
Base.include(@__MODULE__, joinpath(@__DIR__, "..", "cpu", "te_solver.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "legacy_tm.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "refine.jl"))
end
import .ApplScalar: _refinement, _appl_modes!, sqrt_m, fast_rcwa_TE
const _TM_MODE_DEFAULT = :strict
Base.include(@__MODULE__, joinpath(@__DIR__, "..", "cpu", "modes.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "..", "common", "tm_geometry.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "cpu_scan.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "..", "cpu", "grid.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "..", "common", "full_order.jl"))
end
