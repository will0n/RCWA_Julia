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
Base.include(@__MODULE__, joinpath(@__DIR__, "modes.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "cpu_scan.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "..", "cpu", "grid.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "..", "common", "full_order.jl"))

function _standalone(a,lo,hi,k,factor,solver)
    solver in (:cpu,:auto) || (factor===:te && solver===:ipt) ||
        throw(ArgumentError("unsupported AppleAccelerate eigensolver $solver"))
    _host_modes(a,lo,hi,k,factor,solver)
end
end
