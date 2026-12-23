using LinearAlgebra
using ToeplitzMatrices: SymmetricToeplitz
using AppleAccelerate

# Keep the legacy Apple scalar discretization separate from the MKL default.
module ApplScalar
using LinearAlgebra
using ToeplitzMatrices: SymmetricToeplitz
Base.include(@__MODULE__, joinpath(@__DIR__, "common/cpu_solver.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "apple/legacy_tm.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "apple/refine.jl"))
end
import .ApplScalar: _refinement, _appl_modes!, sqrt_m, fast_rcwa_TE
const _TM_MODE_DEFAULT = :strict
Base.include(@__MODULE__, joinpath(@__DIR__, "common/cpu_modes.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "common/tm_geometry.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "apple/cpu_scan.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "common/cpu_grid.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "common/full_order.jl"))
