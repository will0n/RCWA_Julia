# Run with the platform's project in a separate Julia process.
using Test, LinearAlgebra

module WrapperCPU
include(joinpath(@__DIR__, "..", Sys.isapple() ? "rcwa_appl.jl" : "rcwa_MKL.jl"))
end
module WrapperGPU
include(joinpath(@__DIR__, "..", Sys.isapple() ? "rcwa_metal.jl" : "rcwa_CUDA.jl"))
end

if Sys.isapple()
    WrapperGPU.Metal.functional() || error("A functional Metal device is required")
    WrapperGPU.Metal.allowscalar(false)
else
    WrapperGPU.CUDA.functional() || error("A functional CUDA device is required")
    WrapperGPU.CUDA.allowscalar(false)
end
BLAS.set_num_threads(1)

same_fields(a,b; atol=2e-5) =
    all(isapprox(Array(x),Array(y);atol,rtol=5e-4) for (x,y) in zip(a,b))

@testset "Full-order wrappers" begin
    for model in (WrapperCPU,WrapperGPU), N in (0,4,15)
        T = model === WrapperCPU && !Sys.isapple() ? Float64 : Float32
        args = T.((1,.37,.21,1.65,1.1,1,1.2,.71,.11))
        @test same_fields(model.rcwa_TE(args...,N),model.fast_rcwa_TE(args...,N,N))
        if model === WrapperCPU && Sys.isapple()
            # Scalar Apple defaults retain the historical discretization.
            @test same_fields(model.rcwa_TM(args...,N),
                              model.fast_rcwa_TM(args...,N,N;factorization=:legacy))
        else
            @test same_fields(model.rcwa_TM(args...,N),model.fast_rcwa_TM(args...,N,N))
        end
        for factor in (:li,:strict,:direct_p)
            @test same_fields(model.rcwa_TM(args...,N;factorization=factor),
                              model.fast_rcwa_TM(args...,N,N;factorization=factor))
        end
    end
end

@testset "Device solver and mode forwarding" begin
    args = (1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,.71f0,.11f0)
    for solver in (:cpu,:jacobi)
        @test same_fields(WrapperGPU.rcwa_TE(args...,4;eigensolver=solver),
                          WrapperGPU.fast_rcwa_TE(args...,4,4;eigensolver=solver))
        @test same_fields(WrapperGPU.rcwa_TM(args...,4;eigensolver=solver),
                          WrapperGPU.fast_rcwa_TM(args...,4,4;eigensolver=solver))
    end
    waves,angles = Float32[.71,.72],Float32[.11,-.08]
    @test same_fields(WrapperGPU.rcwa_TE(args[1:7]...,waves,angles,4),
                      WrapperGPU.fast_rcwa_TE(args[1:7]...,waves,angles,4,4))
    @test same_fields(WrapperGPU.rcwa_TM(args[1:7]...,waves,angles,4),
                      WrapperGPU.fast_rcwa_TM(args[1:7]...,waves,angles,4,4))
    if !Sys.isapple()
        A = WrapperGPU.te_scan_matrices(1f0,.37f0,1.65f0,1.1f0,1f0,[.71f0],[.11f0],4)
        l,V = WrapperGPU.te_scan_modes(A,4)
        modes = (vec(l),reshape(V,9,9))
        @test same_fields(WrapperGPU.rcwa_TE(args...,4;modes),
                          WrapperGPU.fast_rcwa_TE(args...,4,4;modes))
        # Full Jacobi eigenvector rows exceed one CUDA shared-memory tile.
        @test same_fields(WrapperGPU.rcwa_TE(args...,40;eigensolver=:jacobi),
                          WrapperGPU.fast_rcwa_TE(args...,40,40;eigensolver=:jacobi))
    end
end
