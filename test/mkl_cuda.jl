# Compare both public APIs without mixing their identically named methods.
using CUDA, LinearAlgebra, Test
module CPUModel
include(joinpath(@__DIR__, "..", "rcwa_MKL.jl"))
end
module GPUModel
include(joinpath(@__DIR__, "..", "rcwa_CUDA.jl"))
end

CUDA.allowscalar(false)
BLAS.set_num_threads(1)
@testset "TM MKL versus CUDA physical fields" begin
    for factor in (:li,:strict,:direct_p), nc in (1,5,9,40)
        args = (1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,.71f0,.11f0,40,nc)
        r,t = CPUModel.fast_rcwa_TM(args...;factorization=factor)
        for solver in (:cpu,:jacobi)
            dr,dt = GPUModel.fast_rcwa_TM(args...;factorization=factor,eigensolver=solver)
            @test Array(dr) ≈ r rtol=5e-4 atol=2e-5
            @test Array(dt) ≈ t rtol=5e-4 atol=2e-5
        end
    end
end
