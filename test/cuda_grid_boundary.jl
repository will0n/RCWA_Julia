using Test, LinearAlgebra, CUDA
include(joinpath(@__DIR__,"..","rcwa_CUDA.jl"))
const GridBackend = RCWA_CUDA
CUDA.functional() || error("CUDA device required")
CUDA.allowscalar(false)

@testset "CUDA grid boundary solves and tails" begin
    periods = Float32[604,748,1000]
    depths = Float32[0,304,540,700]
    for nc in (4,5,6,9,10,15,16), factor in (:te,:li,:strict,:direct_p)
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
    for nc in (5,9,15), bad in (:singular,:nan)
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
