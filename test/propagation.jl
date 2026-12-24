# Standalone CUDA scan propagation tests. Run with julia test/propagation.jl.
using Test, LinearAlgebra, CUDA, Random
if !isdefined(@__MODULE__, :fast_rcwa_TE)
    include(joinpath(@__DIR__, "..", "rcwa_CUDA.jl"))
end
if !isdefined(@__MODULE__, :reference_rcwa)
    include(joinpath(@__DIR__, "reference_rcwa.jl"))
end
include(joinpath(@__DIR__, "..", "benchmarks", "pointwise_te.jl"))

CUDA.functional() || error("A functional CUDA device is required")
CUDA.allowscalar(false)

@testset "Pivoted batched solves with one complex RHS" begin
    rng = MersenneTwister(462)
    for n in (2,22,38,98,162)
        # Cyclic row permutations force nontrivial swaps without a poorly
        # conditioned random matrix obscuring errors in the pivot sequence.
        A = randn(rng,ComplexF32,n,n,3)
        for b in 1:3, i in 1:n
            A[mod1(i+b,n),i,b] += 4sqrt(Float32(n))
        end
        rhs = randn(rng,ComplexF32,n,1,3)
        lu_gpu = CuArray(A)
        piv,info,_ = RCWA_CUDA._cublas.getrf_strided_batched!(lu_gpu,true)
        for shared in (true,false)
            x = CuArray(rhs)
            bytes = shared ? n*sizeof(ComplexF32) : 0
            @cuda threads=128 blocks=3 shmem=bytes te_lu_solve_kernel!(lu_gpu,x,piv,info,Val(shared))
            @test all(iszero,Array(info))
            sol = Array(x)
            for b in 1:3
                @test norm(A[:,:,b]*sol[:,1,b]-rhs[:,1,b])/norm(rhs[:,1,b]) < 5e-6
            end
        end
    end
end

function check_propagation(p,f,d,nr,ng,n1,n2,waves,angles,N,Nc;backend=:cpu)
    r,t = fast_rcwa_TE(p,f,d,nr,ng,n1,n2,waves,angles,N,Nc;eigensolver=backend)
    pr,pt = pointwise_fast_rcwa_TE_scan(p,f,d,nr,ng,n1,n2,waves,angles,N,Nc;backend)
    @test r isa CuMatrix{Float32} && t isa CuMatrix{Float32}
    @test size(r) == size(t) == (2Nc+1,length(waves))
    @test Array(r) ≈ Array(pr) rtol=5e-4 atol=2e-5
    @test Array(t) ≈ Array(pt) rtol=5e-4 atol=2e-5
    for b in eachindex(waves)
        args = (p,f,d,nr,ng,n1,n2,waves[b],angles[b],N)
        rr,tt = reference_rcwa(false,args;Nc=Nc)
        @test Array(r)[:,b] ≈ rr rtol=5e-4 atol=2e-5
        @test Array(t)[:,b] ≈ tt rtol=5e-4 atol=2e-5
    end
    return r,t
end

@testset "Scan propagation versus pointwise and Float64" begin
    N = 40
    waves = Float32[.73,.69,.71,.73]
    angles = Float32[.11,0,-.08,.11]
    for Nc in (1,5,9)
        r,t = check_propagation(1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,
                                waves,angles,N,Nc)
        @test Array(r)[:,1] == Array(r)[:,4]
        @test Array(t)[:,1] == Array(t)[:,4]
    end
    # Uniform medium and zero depth exercise degenerate eigenpairs and interfaces.
    check_propagation(1f0,.37f0,.21f0,1.2f0,1.2f0,1.2f0,1.2f0,
                      Float32[.71],Float32[0],8,3)
    check_propagation(1f0,.37f0,0f0,1.65f0,1.1f0,1f0,1.2f0,
                      Float32[.71],Float32[.11],8,3)
    # For normal incidence, order 2 is near the output cutoff n2=1.4.
    check_propagation(1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.4f0,
                      Float32[.700001,.699999],Float32[0,0],8,3)
    check_propagation(1.3f0,.37f0,.21f0,1.65f0,1.1f0,1.45f0,1.2f0,
                      Float32[.71],Float32[-.12],8,3)
    check_propagation(1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,
                      Float32[.71],Float32[0],0,0)
    # Also cover boundary systems beyond the small GPU eigensolver range.
    check_propagation(1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,
                      Float32[.71,.70],Float32[.11,-.08],40,24)
    check_propagation(1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,
                      waves,angles,40,5;backend=:ipt)
end

@testset "Scan backends and supplied modes" begin
    p,f,d,nr,ng,n1,n2 = 1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0
    waves,angles = Float32[.72,.71,.72],Float32[.1,.11,.1]
    N,Nc = 8,3
    A = te_scan_matrices(p,f,nr,ng,n1,waves,angles,N)
    l,v = te_scan_modes(A,Nc;backend=:cpu)
    lhost,vhost = Array(l),Array(v)
    r0,t0 = fast_rcwa_TE(p,f,d,nr,ng,n1,n2,waves,angles,N,Nc;
                         modes=(l,v))
    for backend in (:cpu,:ipt,:jacobi)
        r,t = fast_rcwa_TE(p,f,d,nr,ng,n1,n2,waves,angles,N,Nc;eigensolver=backend)
        @test Array(r) ≈ Array(r0) rtol=5e-4 atol=2e-5
        @test Array(t) ≈ Array(t0) rtol=5e-4 atol=2e-5
    end
    # Force one point through Jacobi and use its modes with the other points.
    lf,vf,s = SmallTEEigen.ipt_batch(A,2Nc+1,(N+1-Nc):(N+1+Nc);
                                     maxiter=0,return_status=true)
    @test all(==(1),s)
    mixed_l,mixed_v = copy(l),copy(v)
    mixed_l[:,2:2] .= lf[:,2:2]
    mixed_v[:,:,2:2] .= vf[:,:,2:2]
    r,t = fast_rcwa_TE(p,f,d,nr,ng,n1,n2,waves,angles,N,Nc;
                       modes=(mixed_l,mixed_v))
    @test Array(r) ≈ Array(r0) rtol=5e-4 atol=2e-5
    @test Array(t) ≈ Array(t0) rtol=5e-4 atol=2e-5
    @test Array(l) == lhost && Array(v) == vhost
    # Precomputed host arrays are also accepted and skip matrix assembly.
    rh,th = fast_rcwa_TE(p,f,d,nr,ng,n1,n2,waves,angles,N,Nc;modes=(lhost,vhost))
    @test Array(rh) == Array(r0) && Array(th) == Array(t0)
    bad_v = copy(v)
    bad_v[:,:,2:2] .= 0f0
    failure = try
        propagate_te_scan(p,f,d,nr,ng,n1,n2,waves,angles,N,Nc,l,bad_v)
        nothing
    catch err
        err
    end
    @test failure isa ErrorException
    @test occursin("point 2",sprint(showerror,failure))
    @test_throws ErrorException propagate_te_scan(p,f,NaN32,nr,ng,n1,n2,waves,angles,N,Nc,l,v)
    @test_throws DimensionMismatch fast_rcwa_TE(p,f,d,nr,ng,n1,n2,waves,angles,N,Nc;
                                                modes=(l[1:end-1,:],v))
    @test_throws DimensionMismatch propagate_te_scan(p,f,d,nr,ng,n1,n2,waves,angles,
                                                     N,Nc,l,v[:,:,1:1])
    @test_throws DimensionMismatch fast_rcwa_TE(p,f,d,nr,ng,n1,n2,waves,angles[1:1],N,Nc)
    @test_throws DimensionMismatch fast_rcwa_TE(p,f,d,nr,ng,n1,n2,Float32[],Float32[],N,Nc)
end
