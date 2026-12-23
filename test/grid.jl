# Same numerical checks on both native CPU/device pairs.
using Test, LinearAlgebra

module GridCPU
include(joinpath(@__DIR__, "..", Sys.isapple() ? "rcwa_appl.jl" : "rcwa_MKL.jl"))
end
module GridGPU
include(joinpath(@__DIR__, "..", Sys.isapple() ? "rcwa_metal.jl" : "rcwa_CUDA.jl"))
end

if !Sys.isapple()
    GridGPU.CUDA.functional() || error("A functional CUDA device is required")
    GridGPU.CUDA.allowscalar(false)
end
BLAS.set_num_threads(1)
include(joinpath(@__DIR__, "grid_checks.jl"))
run_grid_checks(GridCPU)
run_grid_checks(GridGPU; gpu=true)

@testset "Grid GPU eigensolvers and incomplete batches" begin
    periods = Float32[1.1,1.2,1.3]
    depths = Float32[0,.19]
    args = (periods,depths,.37f0,1.65f0,1.1f0,1.15f0,1.2f0,.71f0,4)
    opts = (;Nc=2,orders=[1,0,-1,1],incidence=Float32[.11,-.08,.03],batch_size=4)
    for (fn,solver,factor) in ((:rcwa_TE_grid,:jacobi,nothing),
                              (:rcwa_TE_grid,:ipt,nothing),
                              (:rcwa_TM_grid,:jacobi,:li),
                              (:rcwa_TM_grid,:jacobi,:strict),
                              (:rcwa_TM_grid,:jacobi,:direct_p))
        kw = isnothing(factor) ? (;) : (;factorization=factor)
        cpu = getproperty(GridCPU,fn)(args...;opts...,kw...)
        gpu = getproperty(GridGPU,fn)(args...;opts...,kw...,eigensolver=solver)
        for (a,b) in zip(cpu,gpu)
            @test size(b) == (3,2,4)
            @test Array(b) ≈ a rtol=5e-4 atol=3e-5
        end
    end
end
