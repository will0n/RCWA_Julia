module SimpleRCWA1D
using LinearAlgebra
using ToeplitzMatrices: SymmetricToeplitz
export backend
export RCWA_MKL, RCWA_CUDA, RCWA_Appl, RCWA_Metal
include("namespaces.jl")

export rcwa_TE, rcwa_TM, fast_rcwa_TE, fast_rcwa_TM, rcwa_TE_grid, rcwa_TM_grid
export modes_TE, modes_TM, sqrt_m, xcorr_centered

const _TM_MODE_DEFAULT = :li
include("../common/tm_geometry.jl")
include("../cpu/modes.jl")
include("../cpu/te_solver.jl")
include("../cpu/ipt.jl")
include("../cpu/tm_solver.jl")
include("../cpu/grid.jl")
include("../common/full_order.jl")

"""Return a solver module. Load the platform dependencies before requesting an optional backend."""
function backend(name::Symbol)
    name === :cpu && return SimpleRCWA1D
    ext, packages = if name === :mkl
        (:SimpleRCWA1DMKLExt, "MKL")
    elseif name === :cuda
        (:SimpleRCWA1DCUDAExt, "MKL, CUDA")
    elseif name === :apple
        (:SimpleRCWA1DAppleExt, "AppleAccelerate")
    elseif name === :metal
        (:SimpleRCWA1DMetalExt, "AppleAccelerate, Metal")
    else
        throw(ArgumentError("unknown backend $name"))
    end
    mod = Base.get_extension(SimpleRCWA1D, ext)
    isnothing(mod) && throw(ArgumentError("backend $name unavailable. Install and load with using $packages"))
    mod.solver
end
end
