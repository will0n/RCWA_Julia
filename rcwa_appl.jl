using LinearAlgebra
using ToeplitzMatrices: SymmetricToeplitz
using AppleAccelerate

# Keep the MKL-compatible scalar TM implementation available unchanged.
module ApplScalar
using LinearAlgebra
using ToeplitzMatrices: SymmetricToeplitz
Base.include(@__MODULE__, joinpath(@__DIR__, "common/cpu_solver.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "apple/refine.jl"))
end
import .ApplScalar: _refinement, _appl_modes!, sqrt_m, rcwa_TE, fast_rcwa_TE
Base.include(@__MODULE__, joinpath(@__DIR__, "common/cpu_modes.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "common/tm_geometry.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "apple/cpu_scan.jl"))
