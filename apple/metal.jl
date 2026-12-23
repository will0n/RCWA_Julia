module RCWA_Metal
export rcwa_TE, rcwa_TM, fast_rcwa_TE, fast_rcwa_TM, modes_TE, modes_TM, sqrt_m, xcorr_centered, rcwa_TE_grid, rcwa_TM_grid, fast_rcwa_TE_scan, fast_rcwa_TM_scan
export te_scan_matrices, te_scan_modes, tm_scan_modes, propagate_te_scan
using LinearAlgebra
using ToeplitzMatrices: SymmetricToeplitz
using AppleAccelerate
using Metal

const _TM_MODE_DEFAULT = :strict
Base.include(@__MODULE__, joinpath(@__DIR__, "..", "cpu", "modes.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "..", "common", "tm_geometry.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "..", "common", "cpu_scan.jl"))

@inline sqrt_m(x::Float32) = x >= 0 ? ComplexF32(sqrt(x),0) : ComplexF32(-0f0,-sqrt(-x))

function _check_scan(waves,angles,N,Nc,workers=1)
    length(waves) == length(angles) > 0 ||
        throw(DimensionMismatch("scan vectors must have equal positive length"))
    0 <= Nc <= N || throw(ArgumentError("expected 0 <= Nc <= N"))
    workers isa Integer && 1 <= workers <= Threads.nthreads() ||
        throw(ArgumentError("workers must be between 1 and Threads.nthreads()"))
end

Base.include(@__MODULE__, joinpath(@__DIR__, "propagation.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "eigen.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "..", "common", "device_grid.jl"))

Base.include(@__MODULE__, joinpath(@__DIR__, "metal_te.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "metal_tm.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "..", "common", "full_order.jl"))
end
