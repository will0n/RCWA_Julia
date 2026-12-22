# Standalone CUDA TM verification. Run with julia test/tm.jl.
using Test, LinearAlgebra, CUDA
if !isdefined(@__MODULE__, :fast_rcwa_TM)
    include(joinpath(@__DIR__, "..", "rcwa_CUDA.jl"))
end
if !isdefined(@__MODULE__, :tm_reference)
    include(joinpath(@__DIR__, "tm_reference.jl"))
end

CUDA.functional() || error("A functional CUDA device is required")
CUDA.allowscalar(false)
BLAS.set_num_threads(1)

# A mode may be rescaled or sign-flipped. Compare its W and EW together
# using a single scale per column, so an incorrect EW cannot be hidden.
function check_tm_modes(vals,W,EW,args,nc,factor)
    ref,wr,er = tm_reference_modes(args;Nc=nc,factorization=factor)
    l,w,e = Float64.(Array(vals)),Float64.(Array(W)),Float64.(Array(EW))
    k = 2nc+1
    @test size(w) == size(e) == (k,k)
    @test maximum(abs.(l-ref)) < 3e-4
    for j in 1:k
        x = [w[:,j]; e[:,j]]
        y = [wr[:,j]; er[:,j]]
        scale = dot(y,x)/dot(y,y)
        @test norm(x-scale*y) < 3e-3*max(norm(x),1e-8)
    end
end

@testset "TM scalar and paired scans" begin
    cases = (
        (1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,.71f0,.11f0,40,5),
        (1.3f0,.37f0,.21f0,1.65f0,1.1f0,1.45f0,1.2f0,.71f0,-.12f0,8,3),
        (1f0,.5f0,.21f0,1.2f0,1.2f0,1f0,1.2f0,.71f0,0f0,4,2),
        (1f0,.37f0,0f0,1.65f0,1.1f0,1f0,1.2f0,.71f0,.11f0,4,2),
        (1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,.71f0,0f0,0,0))
    for (idx,c) in enumerate(cases), factor in (:strict,:li,:direct_p)
        args, nc = c[1:10], c[11]
        rr,tt = tm_reference(args;Nc=nc,factorization=factor)
        for solver in (:cpu,:jacobi)
            r,t = fast_rcwa_TM(args...,Int32(nc);eigensolver=solver,factorization=factor)
            @test r isa CuVector{Float32} && t isa CuVector{Float32}
            @test Array(r) ≈ rr rtol=7e-4 atol=3e-5
            @test Array(t) ≈ tt rtol=7e-4 atol=3e-5
        end
        waves = Float32[args[8],args[8]*1.01f0,args[8]]
        angles = Float32[args[9],-args[9],args[9]]
        r,t = fast_rcwa_TM_scan(args[1:7]...,waves,angles,args[10],nc;
                                backend=:cpu,factorization=factor,workers=1)
        @test size(r) == size(t) == (2nc+1,3)
        @test Array(r)[:,1] == Array(r)[:,3]
        @test Array(t)[:,1] == Array(t)[:,3]
        for b in eachindex(waves)
            scanargs = (args[1:7]...,waves[b],angles[b],args[10])
            br,bt = tm_reference(scanargs;Nc=nc,factorization=factor)
            @test Array(r)[:,b] ≈ br rtol=7e-4 atol=3e-5
            @test Array(t)[:,b] ≈ bt rtol=7e-4 atol=3e-5
        end
    end
end

@testset "TM full-basis modes and truncation" begin
    args = (1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,.71f0,.11f0,40)
    p,f,d,nr,ng,n1,n2,wave,angle,N = args
    for factor in (:strict,:li,:direct_p), nc in (1,5,9), backend in (:cpu,:jacobi)
        l,w,e = tm_scan_modes(p,f,nr,ng,n1,Float32[wave],Float32[angle],N,nc;
                              backend=backend,factorization=factor,workers=1)
        @test size(l) == (2nc+1,1)
        check_tm_modes(l[:,1],w[:,:,1],e[:,:,1],args,nc,factor)
    end
    # Full physical rows on a small problem allow direct mode comparison.
    small = (args[1:9]...,4)
    for factor in (:strict,:li,:direct_p)
        for backend in (:cpu,:jacobi)
            l,w,e = tm_scan_modes(small[1],small[2],small[4],small[5],small[6],
                Float32[small[8]],Float32[small[9]],4,4;backend=backend,
                factorization=factor)
            check_tm_modes(l[:,1],w[:,:,1],e[:,:,1],small,4,factor)
        end
    end
end

@testset "Transformed Jacobi row tiling, untruncated fields and P placement" begin
    args=(1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,.71f0,.11f0,40)
    p,f,d,nr,ng,n1,n2,wave,angle,N=args
    # All 81 rows require two shared-memory chunks. Also check that the
    # retained W is independent of requested row count, up to the column sign.
    for factor in (:strict,:li,:direct_p)
        full = tm_scan_modes(p,f,nr,ng,n1,[wave],[angle],N,N;
                             backend=:jacobi,factorization=factor)
        part = tm_scan_modes(p,f,nr,ng,n1,[wave],[angle],N,5;
                             backend=:jacobi,factorization=factor)
        l,w,ew = map(x->Float64.(Array(x)),full)
        @test size(w) == (81,81,1)
        @test all(isfinite,l) && all(isfinite,w) && all(isfinite,ew)
        @test l[1:11,1] ≈ Array(part[1])[:,1] atol=1e-5
        @test w[36:46,1:11,1] ≈ Array(part[2])[:,:,1] atol=1e-5
        r,t=fast_rcwa_TM(args...,N;eigensolver=:jacobi,factorization=factor)
        rr,tt=tm_reference(args;Nc=N,factorization=factor)
        @test Array(r) ≈ rr rtol=5e-4 atol=2e-5
        @test Array(t) ≈ tt rtol=5e-4 atol=2e-5
    end
    # The reciprocal Toeplitz operator is distinct from inverse(E).
    _,tli=fast_rcwa_TM(args...,5;factorization=:li)
    _,td=fast_rcwa_TM(args...,5;factorization=:direct_p)
    @test maximum(abs.(Array(tli)-Array(td))) > 1e-5
    @test_throws ArgumentError fast_rcwa_TM(p,f,d,nr,0f0,n1,n2,wave,angle,N,5)
    @test_throws ArgumentError fast_rcwa_TM(args[1:9]...,41,5;eigensolver=:jacobi)
    @test_throws DimensionMismatch SmallTEEigen.jacobi_transformed_batch(
        CUDA.zeros(Float32,5,5,1),3,2:4,CUDA.zeros(Float32,3,5))
end

@testset "TM invalid arguments" begin
    args = (1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,.71f0,.11f0,8)
    @test_throws ArgumentError fast_rcwa_TM(args...,9)
    @test_throws ArgumentError fast_rcwa_TM(args...,3;factorization=:unknown)
    @test_throws ArgumentError fast_rcwa_TM(args...,3;eigensolver=:unknown)
    @test_throws DimensionMismatch fast_rcwa_TM_scan(args[1:7]...,Float32[.71],Float32[],8,3)
    @test_throws DimensionMismatch fast_rcwa_TM_scan(args[1:7]...,Float32[],Float32[],8,3)
    @test_throws ArgumentError tm_reference_modes((args[1:4]...,0f0,args[6:10]...);Nc=3)
    @test_throws ArgumentError tm_reference_modes(args;Nc=3,factorization=:unknown)
end

@testset "Default solver and native Integer orders" begin
    args = (1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,.71f0,.11f0,8)
    rr,tt = tm_reference(args;Nc=3,factorization=:li)
    r,t = fast_rcwa_TM(args...,3)
    r0,t0 = fast_rcwa_TM(args...,Int32(3);eigensolver=:cpu,factorization=:li)
    @test Array(r) == Array(r0) && Array(t) == Array(t0)
    @test Array(r) ≈ rr rtol=7e-4 atol=3e-5
    @test Array(t) ≈ tt rtol=7e-4 atol=3e-5
    same(x,y) = all(Array(a) == Array(b) for (a,b) in zip(x,y))
    @test same(rcwa_TM(args...),fast_rcwa_TM(args...,8;eigensolver=:cpu,factorization=:li))
    @test same(rcwa_TM(args...;factorization=:strict),fast_rcwa_TM(args...,8;factorization=:strict))
    scan = (args[1:7]...,Float32[.71,.72],Float32[.11,.12],8,3)
    explicit = fast_rcwa_TM(scan...;eigensolver=:cpu,factorization=:li)
    @test same(fast_rcwa_TM(scan...),explicit)
    @test same(fast_rcwa_TM_scan(scan...),explicit)
    modeargs = (scan[1],scan[2],scan[4:6]...,scan[8:end]...)
    @test same(tm_scan_modes(modeargs...),tm_scan_modes(modeargs...;backend=:cpu,factorization=:li))
    @test !same(explicit,fast_rcwa_TM(scan...;factorization=:strict))
    # Existing scalar TE callers may also use native Int orders.
    tr,tt = fast_rcwa_TE(args...,3)
    @test length(tr) == length(tt) == 7
    @test all(isfinite,Array(tr)) && all(isfinite,Array(tt))
end
