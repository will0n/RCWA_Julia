using Test, LinearAlgebra
include("../rcwa_metal.jl")
include("reference_rcwa.jl")
include("tm_reference.jl")

Metal.functional() || error("A functional Metal device is required")
Metal.allowscalar(false)

const params = (1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0)
function check_efficiencies(result,ref;full=false)
    r,t = result
    @test r isa MtlArray{Float32,1} && t isa MtlArray{Float32,1}
    @test Array(r) ≈ ref[1] rtol=7e-4 atol=3e-5
    @test Array(t) ≈ ref[2] rtol=7e-4 atol=3e-5
    if full
        @test sum(Array(r))+sum(Array(t)) ≈ 1 atol=3e-4
    end
end

@testset "Metal scalar and full order" begin
    for args in ((params...,.71f0,.11f0,Int32(0)),
                 (params...,.71f0,.11f0,4),
                 (1f0,.5f0,.2f0,1.2f0,1.2f0,1.2f0,1.2f0,.71f0,0f0,4),
                 (1f0,.37f0,0f0,1.65f0,1.1f0,1f0,1.2f0,.71f0,.11f0,4),
                 (params...,.71f0,.11f0,Int32(40)))
        N = args[end]
        check_efficiencies(rcwa_TE(args...),reference_rcwa(false,args);full=true)
        check_efficiencies(rcwa_TM(args...),tm_reference(args;Nc=N);full=true)
        nc = min(N,Int32(5))
        for factor in (:li,:strict,:direct_p)
            check_efficiencies(fast_rcwa_TM(args...,nc;factorization=factor),
                               tm_reference(args;Nc=nc,factorization=factor))
        end
    end
end

@testset "Paired scans, device solvers and truncation" begin
    waves,angles = Float32[.71,.72,.71],Float32[.11,-.08,.11]
    workers = min(2,Threads.nthreads())
    for (n,k) in ((8,3),(40,5),(40,9)), solver in (:cpu,:jacobi,:ipt)
        for factor in (nothing,:li,:strict,:direct_p)
            solver === :ipt && !isnothing(factor) && continue
            args = (params...,waves,angles,n,Int32(k))
            r,t = if isnothing(factor)
                fast_rcwa_TE(args...;eigensolver=solver,workers)
            else
                fast_rcwa_TM(args...;eigensolver=solver,factorization=factor,workers)
            end
            @test r isa MtlArray{Float32,2} && t isa MtlArray{Float32,2}
            @test size(r) == size(t) == (2k+1,3)
            R,T = Array(r),Array(t)
            @test R[:,1] == R[:,3] && T[:,1] == T[:,3]
            for i in 1:2
                a = (params...,waves[i],angles[i],n)
                rr,tt = isnothing(factor) ? reference_rcwa(false,a;Nc=k) :
                         tm_reference(a;Nc=k,factorization=factor)
                @test R[:,i] ≈ rr rtol=7e-4 atol=3e-5
                @test T[:,i] ≈ tt rtol=7e-4 atol=3e-5
            end
        end
    end
    # Both the Jacobi row chunks and the large boundary matrix use multiple passes.
    full = (params...,.71f0,.11f0,40)
    check_efficiencies(rcwa_TM(full...;eigensolver=:jacobi),tm_reference(full;Nc=40);full=true)
end

@testset "Cached modes, callbacks and errors" begin
    p,f,d,nr,ng,n1,n2 = params
    waves,angles = Float32[.71,.72],Float32[.11,-.08]
    args = (params...,waves,angles,8,3)
    A = te_scan_matrices(p,f,nr,ng,n1,waves,angles,8)
    modes = te_scan_modes(A,3)
    l,v = map(Array,modes)
    result = fast_rcwa_TE(args...;modes)
    @test map(Array,result) == map(Array,fast_rcwa_TE(args...;modes=(l,v)))
    a = (params...,waves[1],angles[1],8,3)
    cb = (A,k,rows) -> (l[:,1],v[:,:,1])
    @test map(Array,fast_rcwa_TE(a...;eigensolver=cb)) ==
          map(Array,fast_rcwa_TE(a...;modes=(l[:,1],v[:,:,1])))
    @test map(Array,modes) == (l,v)
    diag = MtlArray(reshape(Matrix(Diagonal(Float32.(1:17))),17,17,1))
    for it in (0,12)
        vals,vecs,flags = _metal_eigen(diag,7,1:7;ipt=true,maxiter=it,return_status=true)
        @test flags == [Int(it==0)]
        @test vec(Array(vals)) ≈ Float32.(1:7)
        @test abs.(Array(vecs)[:,:,1]) ≈ Matrix{Float32}(I,7,7)
    end
    v[:,:,2] .= 0
    err = try
        fast_rcwa_TE(args...;modes=(l,v))
        nothing
    catch e
        e
    end
    @test err isa ErrorException && occursin("point 2",sprint(showerror,err))
    @test_throws DimensionMismatch fast_rcwa_TE(args...;modes=(l[:,1:1],v))
    @test_throws DimensionMismatch fast_rcwa_TM(params...,waves,angles[1:1],8,3)
    @test_throws ArgumentError fast_rcwa_TM(args...;factorization=:bad)
    @test_throws ArgumentError fast_rcwa_TM(args...;workers=0)
    @test_throws ArgumentError fast_rcwa_TE(args...;eigensolver=:bad)
    @test_throws ArgumentError fast_rcwa_TE(params...,waves,angles,3,4)
    @test_throws ArgumentError fast_rcwa_TM(params...,waves,angles,41,3;eigensolver=:jacobi)
    @test_throws ArgumentError fast_rcwa_TE(params...,waves,angles,40,10;eigensolver=:ipt)
end

@testset "Cutoff, nonfinite input and large batches" begin
    for λ in (.700001f0,.699999f0)
        args = (1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.4f0,λ,0f0,8)
        check_efficiencies(fast_rcwa_TE(args...,3),reference_rcwa(false,args;Nc=3))
        check_efficiencies(fast_rcwa_TM(args...,3),tm_reference(args;Nc=3))
    end
    bad = zeros(Float32,9,9,1)
    bad[3,7,1] = NaN32
    for solver in (:ipt,:jacobi)
        @test_throws ErrorException te_scan_modes(MtlArray(bad),2;backend=solver)
    end
    waves = collect(range(.68f0,.74f0;length=128))
    angles = fill(.11f0,length(waves))
    for (fn,solver) in ((fast_rcwa_TE,:ipt),(fast_rcwa_TM,:jacobi))
        r,t = map(Array,fn(params...,waves,angles,40,5;eigensolver=solver))
        @test all(isfinite,r) && all(isfinite,t)
        for b in (1,67,128)
            a = (params...,waves[b],angles[b],40)
            rr,tt = fn === fast_rcwa_TE ? reference_rcwa(false,a;Nc=5) : tm_reference(a;Nc=5)
            @test r[:,b] ≈ rr rtol=7e-4 atol=3e-5
            @test t[:,b] ≈ tt rtol=7e-4 atol=3e-5
        end
    end
end

@testset "Metal grid pivoting and batch reuse" begin
    periods = Float32[604,748,1000]
    depths = Float32[0,304,540,700]
    # Exercise both sides of every shared-memory size transition, including
    # the general device-memory path. Three batches with a short tail.
    for nc in (4,5,6,9,10,15,16), factor in (:te,:li,:strict,:direct_p)
        fn = factor == :te ? rcwa_TE_grid : rcwa_TM_grid
        scalar = factor == :te ? fast_rcwa_TE : fast_rcwa_TM
        opts = factor == :te ? (;) : (;factorization=factor)
        args = (periods,depths,.3f0,1.457f0,1f0,1f0,1.457f0,632.8f0,16)
        r,t = map(Array,fn(args...;Nc=nc,incidence=:littrow,batch_size=5,
                           eigensolver=:jacobi,opts...))
        @test size(r) == size(t) == (3,4,2nc+1)
        for i in eachindex(periods), j in eachindex(depths)
            p = periods[i]
            theta = asin(632.8f0/(2p))
            rr,tt = scalar(p,.3f0,depths[j],1.457f0,1f0,1f0,1.457f0,632.8f0,
                           theta,16,nc;eigensolver=:jacobi,opts...)
            @test r[i,j,:] == Array(rr)
            @test t[i,j,:] == Array(tt)
        end
    end
    # A zero modal basis makes the second period singular. Make sure the
    # final status download reports its first occurrence across batches.
    W = zeros(Float32,11,11,2)
    W[:,:,1] .= Matrix{Float32}(I,11,11)
    @test_throws "singular boundary matrix at grid point 2" RCWA_Metal._grid_propagate(
        Float32[1,1],Float32[.2,.3],1f0,1.457f0,.71f0,Float32[0,0],5,5,
        fill(-1f0,11,2),W,nothing,[0],1)
end
