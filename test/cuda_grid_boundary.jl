using Test, LinearAlgebra, CUDA
include(joinpath(@__DIR__,"..","rcwa_CUDA.jl"))
const GridBackend = RCWA_CUDA
CUDA.functional() || error("CUDA device required")
CUDA.allowscalar(false)

@testset "CUDA grid boundary solves and tails" begin
    periods = Float32[604,748,1000]
    depths = Float32[0,304,540,700]
    for nc in 0:16, factor in (:te,:li,:strict,:direct_p)
        fn = factor === :te ? GridBackend.rcwa_TE_grid : GridBackend.rcwa_TM_grid
        scalar = factor === :te ? GridBackend.fast_rcwa_TE : GridBackend.fast_rcwa_TM
        kw = factor === :te ? (;) : (;factorization=factor)
        args = (periods,depths,.3f0,1.457f0,1f0,1f0,1.457f0,632.8f0,16)
        r,t = map(Array,fn(args...;Nc=nc,incidence=:littrow,batch_size=5,
                            eigensolver=:jacobi,kw...))
        @test size(r) == size(t) == (3,4,2nc+1)
        for i in eachindex(periods), j in eachindex(depths)
            p = periods[i]
            theta = asin(632.8f0/(2p))
            rr,tt = scalar(p,.3f0,depths[j],1.457f0,1f0,1f0,1.457f0,
                           632.8f0,theta,16,nc;eigensolver=:jacobi,kw...)
            @test r[i,j,:] ≈ Array(rr) atol=2e-5 rtol=5e-4
            @test t[i,j,:] ≈ Array(tt) atol=2e-5 rtol=5e-4
        end
    end
    for nc in (0,3,5,9,15), bad in (:singular,:nan)
        k = 2nc+1
        W = zeros(Float32,k,k,2)
        W[:,:,1] .= Matrix{Float32}(I,k,k)
        bad === :nan && (W[:,:,2] .= NaN32)
        vals = fill(-1f0,k,2)
        err = try
            GridBackend._grid_propagate(Float32[1,1],Float32[.2,.3],1f0,1.457f0,
                .71f0,Float32[0,0],nc,nc,CuArray(vals),CuArray(W),nothing,[0],1)
            nothing
        catch e
            e
        end
        @test err isa ErrorException
        @test occursin("grid point 2",sprint(showerror,err))
    end
    # Vary the angle and chunk boundaries independently of the Littrow
    # symmetry. Selected rows need not be consecutive or sorted.
    for fn in (GridBackend.rcwa_TE_grid,GridBackend.rcwa_TM_grid)
        args = (Float32[620,710,880], Float32[0,280,490,630],
                .37f0,1.65f0,1.1f0,1f0,1.2f0,532f0,15)
        opts = (;incidence=Float32[-.08,0,.22],orders=[1,0,-1,1],Nc=15)
        single = map(Array,fn(args...;opts...,batch_size=1))
        for limit in (5,12,1024)
            @test map(Array,fn(args...;opts...,batch_size=limit)) == single
        end
    end
end

@testset "CUDA automatic grid batches" begin
    choose = GridBackend._grid_auto_batch
    @test choose(1,0) == 1
    @test choose(397^2,3) == 32768
    @test choose(397^2,15) == 8192
    # At Nc=16 the explicit 66×66 ComplexF32 matrix alone takes 34,848
    # bytes per point, so a 512-point block would exceed 16 MiB.
    @test choose(397^2,16) == 256
    @test choose(397^2,40) == 64
    @test choose(397^2,500) == 1
    for fn in (GridBackend.rcwa_TE_grid,GridBackend.rcwa_TM_grid)
        args = (604:3:1000,304:700,.3,1.457,1.,1.,1.457,632.8,15)
        opts = (;Nc=3,orders=[1,-1,0,1])
        ref = map(Array,fn(args...;opts...,batch_size=1024))
        @test map(Array,fn(args...;opts...)) == ref
        @test map(Array,fn(args...;opts...,batch_size=:auto)) == ref
        @test map(Array,fn(args...;opts...,batch_size=Int32(90000))) == ref
        large = (604:4:680,304:4:380,.3,1.457,1.,1.,1.457,632.8,16)
        # Compare automatic cuBLAS batches (256 + tail) with a single batch.
        split = map(Array,fn(large...;Nc=16,orders=-2:2))
        whole = map(Array,fn(large...;Nc=16,orders=-2:2,batch_size=1024))
        @test all(isapprox(x,y;atol=2e-5,rtol=5e-4) for (x,y) in zip(split,whole))
        for invalid in (0,-1,0.5,:other)
            @test_throws ArgumentError fn(args...;opts...,batch_size=invalid)
        end
    end
end
