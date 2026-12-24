using Test, CUDA, LinearAlgebra
module AutoTestCUDA
include("../cuda/cuda.jl")
end
const GAuto = AutoTestCUDA.RCWA_CUDA
CUDA.functional() || error("CUDA required")
CUDA.allowscalar(false)
BLAS.set_num_threads(1)
auto_equal(a,b) = all(Array(x) == Array(y) for (x,y) in zip(a,b))

@testset "CUDA automatic solver" begin
    a = (1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0)
    wave, angle = .71f0,.11f0
    for (n,nc,solver) in ((1,1,:jacobi),(2,2,:ipt),(39,3,:ipt),(39,4,:jacobi),
                           (40,9,:ipt),(40,10,:jacobi),(41,3,:cpu))
        @test GAuto._select_eigensolver(:auto,:TE,n,nc) == solver
        @test GAuto._select_eigensolver(:auto,:TM,n,nc) == (n>40 ? :cpu : :jacobi)
    end
    for (n,nc,te,tm) in ((0,0,:jacobi,:jacobi),(4,2,:ipt,:jacobi),
                          (10,5,:jacobi,:jacobi),(40,5,:ipt,:jacobi),
                          (41,3,:cpu,:cpu))
        for (fn,solver) in ((GAuto.fast_rcwa_TE,te),(GAuto.fast_rcwa_TM,tm))
            args = (a...,wave,angle,n,nc)
            @test auto_equal(fn(args...;eigensolver=:auto),fn(args...;eigensolver=solver))
            @test auto_equal(fn(args...),fn(args...;eigensolver=:cpu))
        end
    end
    for (full,fast,solver) in ((GAuto.rcwa_TE,GAuto.fast_rcwa_TE,:ipt),
                                (GAuto.rcwa_TM,GAuto.fast_rcwa_TM,:jacobi))
        @test auto_equal(full(a...,wave,angle,3;eigensolver=:auto),
                         fast(a...,wave,angle,3,3;eigensolver=solver))
        waves,angles = Float32[.71,.72],Float32[.11,-.08]
        @test auto_equal(fast(a...,waves,angles,4,2;eigensolver=:auto),
                         fast(a...,waves,angles,4,2;eigensolver=solver))
    end
    for factor in (:li,:strict,:direct_p)
        args = (a...,wave,angle,4,2)
        @test auto_equal(GAuto.fast_rcwa_TM(args...;eigensolver=:auto,factorization=factor),
                         GAuto.fast_rcwa_TM(args...;eigensolver=:jacobi,factorization=factor))
    end
    periods,depths = Float32[1,1.1],Float32[.1,.2]
    for (fn,solver) in ((GAuto.rcwa_TE_grid,:ipt),(GAuto.rcwa_TM_grid,:jacobi))
        args = (periods,depths,.37f0,1.65f0,1.1f0,1f0,1.2f0,wave,4)
        @test auto_equal(fn(args...;Nc=2,eigensolver=:auto),
                         fn(args...;Nc=2,eigensolver=solver))
    end
end
