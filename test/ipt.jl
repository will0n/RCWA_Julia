# Standalone CUDA correctness tests. Run with julia test/ipt.jl.
using Test, LinearAlgebra, CUDA, Random

if !isdefined(@__MODULE__, :rcwa_TE)
    include(joinpath(@__DIR__, "..", "rcwa_CUDA.jl"))
end
if !isdefined(@__MODULE__, :reference_rcwa)
    include(joinpath(@__DIR__, "reference_rcwa.jl"))
end
if !isdefined(@__MODULE__, :fast_rcwa_TE_scan)
    include(joinpath(@__DIR__, "..", "experimental", "te_scan.jl"))
end

CUDA.functional() || error("A functional CUDA device is required")
CUDA.allowscalar(false)
const IPT = SmallTEEigen

function ipt_check(A, values, vectors, rows; full=false)
    L, V = Array(values), Array(vectors)
    k = length(L)
    @test size(V) == (length(rows), k)
    @test all(isfinite, L) && all(isfinite, V)
    @test issorted(L)
    ref = eigen(Symmetric(Float64.(A)))
    @test maximum(abs.(Float64.(L)-ref.values[1:k])) < 1e-4
    # Compare projectors for partial rows to handle arbitrary eigenvector signs.
    P = Float64.(V)*Float64.(V)'
    P0 = ref.vectors[rows,1:k]*ref.vectors[rows,1:k]'
    @test norm(P-P0) < 4e-3
    if full
        W = Float64.(V)
        @test maximum(norm(Float64.(A)*W[:,j]-L[j]*W[:,j]) for j in 1:k) < 2e-4
        @test norm(W'W-I) < 2e-4
    end
end

@testset "IPT eigenpairs" begin
    rng = MersenneTwister(831)
    for n in (5, 17, 41, 81)
        # Diagonally dominant symmetric matrices and a dense fallback case.
        R = randn(rng, Float32, n, n)
        A = Matrix(Symmetric((R+R')*0.015f0 + Diagonal(Float32.(1:n))))
        G = CuArray(A)
        for k in unique((1, min(3,n), min(19,n)))
            for rows in (1:n, max(1,n÷2-1):min(n,n÷2+1))
                l,v,s = IPT.ipt(G,k,rows;return_status=true)
                @test length(s) == 1 && s[1] in (0,1)
                ipt_check(A,l,v,rows;full=length(rows)==n)
            end
        end
        @test Array(G) == A
    end
end

@testset "IPT batch, fallback and invalid input" begin
    n, k = 17, 3
    rng = MersenneTwister(15)
    diagonal = Matrix(Diagonal(Float32.(1:n)))
    R = randn(rng,Float32,n,n)
    dense = Matrix(Symmetric(R+R'))
    batch = cat(diagonal,dense,diagonal;dims=3)
    G = CuArray(batch)
    l,v,s = IPT.ipt_batch(G,k,1:n;maxiter=0,return_status=true)
    @test s == [1,1,1]
    for b in 1:3
        ipt_check(batch[:,:,b],l[:,b],v[:,:,b],1:n;full=true)
    end
    l,v,s = IPT.ipt_batch(G,k,1:n;maxiter=1,return_status=true)
    @test length(s) == 3 && all(x -> x in (0,1),s)
    @test s[1] == 0 && s[3] == 0 && s[2] == 1
    for b in 1:3
        ipt_check(batch[:,:,b],l[:,b],v[:,:,b],1:n;full=true)
    end
    @test Array(G) == batch
    bad = copy(batch)
    bad[2,3,2] = NaN32
    @test_throws ErrorException IPT.ipt_batch(CuArray(bad),k,1:n)
    @test_throws ErrorException IPT.ipt(CuArray(fill(Inf32,n,n)),k,1:n)
    @test_throws ArgumentError IPT.ipt(CuArray(diagonal),0,1:n)
    @test_throws ArgumentError IPT.ipt(CuArray(diagonal),k,0:2)
    @test_throws ArgumentError IPT.ipt(CuArray(diagonal),k,1:n;maxiter=-1)
    @test_throws ArgumentError IPT.ipt(CuArray(diagonal),2,1:n)
    @test_throws ArgumentError IPT.ipt(CUDA.zeros(Float32,83,83),k,1:n)
    @test_throws ArgumentError IPT.ipt_batch(CUDA.zeros(Float32,17,17,0),k,1:n)
end

@testset "81 harmonics, mixed acceptance and GPU Jacobi recovery" begin
    # One block is used per point. A failed point must not invalidate or
    # overwrite the accepted points, even when full Jacobi rows need two launches.
    waves = Float32[.71,.71,.71,.71]
    angles = Float32[.11,0,.11,asin(.71f0/2)]
    A = te_scan_matrices(1f0,.37f0,1.65f0,1.1f0,1f0,waves,angles,40)
    C = Array(A)
    for k in (3,11,19)
        l,w,flags = IPT.ipt_batch(A,k,1:81;return_status=true)
        @test flags[1] == flags[3] == 0
        # Preserve coverage of mixed acceptance and multi-launch fallback
        # even when the new rotation accepts all four points.
        old_l,old_w,old_flags,stats = IPT.ipt_batch(A,k,1:81;
            adaptive=false,return_status=true,return_stats=true)
        @test old_flags == [0,1,0,1]
        @test stats.counts[:accepted] == 2
        @test sum(values(stats.counts)) == 4
        for p in (2,4)
            ipt_check(C[:,:,p],old_l[:,p],old_w[:,:,p],1:81;full=true)
        end
        @test l isa CuArray{Float32,2}
        @test w isa CuArray{Float32,3}
        for p in eachindex(waves)
            ipt_check(C[:,:,p],l[:,p],w[:,:,p],1:81;full=true)
        end
        rows = (41-k÷2):(41+k÷2)
        lc,wc,fc = IPT.ipt_batch(A,k,rows;return_status=true)
        @test fc == flags
        @test Array(lc) == Array(l)
        @test Array(wc) == Array(w)[rows,:,:]
    end
    @test Array(A) == C
    args=(1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,.71f0,.11f0,Int32(40))
    rr,tt=reference_rcwa(false,args;Nc=5)
    for solver in (:cpu,:jacobi,:ipt)
        r,t=fast_rcwa_TE(args...,Int32(5);eigensolver=solver)
        @test Array(r) ≈ rr atol=2e-5 rtol=5e-4
        @test Array(t) ≈ tt atol=2e-5 rtol=5e-4
    end
    @test_throws ArgumentError fast_rcwa_TE(args...,Int32(5);eigensolver=:unknown)
end

@testset "IPT RCWA and scan" begin
    N, Nc = Int32(8), Int32(3)
    for (nr,ng,f) in ((1.2f0,1.2f0,.37f0), (1.65f0,1.1f0,.37f0),
                      (3.5f0,1f0,.5f0))
        args = (1f0,f,.21f0,nr,ng,1f0,1.2f0,.71f0,.11f0,N)
        ref_r,ref_t = reference_rcwa(false,args;Nc=Nc)
        for solver in (:ipt, IPT.ipt)
            r,t = fast_rcwa_TE(args...,Nc;eigensolver=solver)
            @test Array(r) ≈ ref_r rtol=5e-4 atol=2e-5
            @test Array(t) ≈ ref_t rtol=5e-4 atol=2e-5
        end
    end
    waves = Float32[.70,.71,.72]
    angles = Float32[.10,.11,.12]
    r,t = fast_rcwa_TE_scan(1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,
                             waves,angles,N,Nc;backend=:ipt)
    for b in eachindex(waves)
        args = (1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,waves[b],angles[b],N)
        ref_r,ref_t = reference_rcwa(false,args;Nc=Nc)
        @test Array(r)[:,b] ≈ ref_r rtol=5e-4 atol=2e-5
        @test Array(t)[:,b] ≈ ref_t rtol=5e-4 atol=2e-5
    end
    # The callback and precomputed modes paths must agree with the solver path.
    args = (1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,.71f0,.11f0,N)
    saved = Ref{Any}(nothing)
    callback = function (A,k,rows)
        saved[] = IPT.ipt(A,k,rows)
        return saved[]
    end
    r1,t1 = fast_rcwa_TE(args...,Nc;eigensolver=callback)
    r2,t2 = fast_rcwa_TE(args...,Nc;modes=saved[])
    @test Array(r1) ≈ Array(r2) atol=2e-6
    @test Array(t1) ≈ Array(t2) atol=2e-6
end

@testset "CUDA adaptive Littrow pairs and rejection diagnostics" begin
    w,p = 632.8f0,600f0
    a = asin(0.5f0*w/p)
    A = te_scan_matrices(p,.5f0,1.457f0,1f0,1f0,fill(w,3),Float32[a,-a,0],40)
    C = Array(A)
    l,V,s,stats = IPT.ipt_batch(A,7,1:81;return_status=true,return_stats=true)
    @test s == zeros(Int32,3)
    @test stats.counts == Dict(:accepted=>3)
    for j in 1:3
        ipt_check(C[:,:,j],l[:,j],V[:,:,j],1:81;full=true)
    end
    _,_,forced = IPT.ipt_batch(A,7,38:44;maxiter=0,return_stats=true)
    @test forced.counts == Dict(:disabled=>3)
    _,_,flags,old = IPT.ipt(A[:,:,1],7,38:44;adaptive=false,return_status=true,return_stats=true)
    @test flags == [1]
    @test only(old.reasons) in (:zero_denominator,:nonfinite)
    @test Array(A) == C
end

@testset "CUDA IPT device scratch visibility" begin
    w = .71f0
    t = asin(w/2)
    A = te_scan_matrices(1f0,.37f0,1.65f0,1.1f0,1f0,fill(w,3),Float32[t,-t,.11],40)
    l,V,s = IPT.ipt_batch(A,7,1:81;return_status=true)
    @test all(iszero,s)
    scratch = similar(A)
    for _ in 1:3
        v,W,status = similar(l),similar(V),CUDA.zeros(Int32,3)
        fill!(scratch,NaN32)
        @cuda threads=648 blocks=3 maxregs=64 IPT.ipt_kernel!(
            v,W,status,A,Int32(1),Int32(12),Val(81),Val(8),scratch,Val(12),Val(true))
        @test Array(status)==s
        @test Array(v) ≈ Array(l) atol=1e-5
        for j in 1:3
            ipt_check(Array(A)[:,:,j],v[:,j],W[:,:,j],1:81;full=true)
        end
    end
end
