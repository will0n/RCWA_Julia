using Test, LinearAlgebra, Metal
include(joinpath(@__DIR__,"..","rcwa_metal.jl"))
const GridBackend = RCWA_Metal

@testset "Metal grid boundary solves and tails" begin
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
                .71f0,Float32[0,0],nc,nc,MtlArray(vals),MtlArray(W),nothing,[0],1)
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
        for limit in (:auto,5,12,1024)
            @test map(Array,fn(args...;opts...,batch_size=limit)) == single
        end
    end
end

@testset "Metal automatic batches" begin
    choose=GridBackend._grid_auto_batch
    for nc in 0:15
        @test choose(157609,nc)==8192
        @test choose(28,nc)==28
    end
    @test choose(157609,16)==1024
    @test choose(157609,40)<1024
    for fn in (GridBackend.rcwa_TE_grid,GridBackend.rcwa_TM_grid)
        a=(604:700,304:400,.3,1.457,1.,1.,1.457,632.8,15)
        for c in (0,1,2,3,4,5,9,15)
            r=map(Array,fn(a...;Nc=c))
            @test r==map(Array,fn(a...;Nc=c,batch_size=257))
        end
        @test_throws ArgumentError fn(a...;batch_size=:invalid)
        @test_throws ArgumentError fn(a...;batch_size=-1)
    end
end

@testset "N=40 adaptive grid IPT" begin
    ps=collect(Float32,604:4:1000)
    ang=asin.(632.8f0 ./ (2f0 .* ps))
    A=GridBackend.te_scan_matrices(1f0,.3f0,1.457f0,1f0,1f0,632.8f0 ./ ps,ang,40)
    for c in (1,3,5,7,9)
        q,V=GridBackend._grid_te_modes(A,c,:ipt,1)
        a,b,status=GridBackend._metal_eigen(A,2c+1,41-c:41+c;ipt=true,adaptive=true,return_status=true)
        @test all(iszero,status)
        @test Array(q)==Array(a) && Array(V)==Array(b)
        args=(ps,Float32[0,320,600],.3f0,1.457f0,1f0,1f0,1.457f0,632.8f0,40)
        grid(s)=map(Array,GridBackend.rcwa_TE_grid(args...;Nc=c,eigensolver=s,batch_size=13))
        @test all(isapprox(x,y;atol=2e-5,rtol=5e-4) for (x,y) in zip(grid(:ipt),grid(:jacobi)))
    end
end
