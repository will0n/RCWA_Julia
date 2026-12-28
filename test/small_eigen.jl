# Includes the existing 163 CPU-reference/GPU regression checks.
include(joinpath(@__DIR__,"cuda_reference_suite.jl"))
using Test, LinearAlgebra, CUDA, Random
if !isdefined(@__MODULE__, :fast_rcwa_TE)
    include(joinpath(@__DIR__, "..", "rcwa_CUDA.jl"))
end
if !isdefined(@__MODULE__, :SmallTEEigen)
    include(joinpath(@__DIR__, "..", "cuda", "eigen.jl"))
end
using .SmallTEEigen
CUDA.allowscalar(false)
include(joinpath(@__DIR__, "te_input_reference.jl"))

@testset "Small CUDA Jacobi eigenpairs" begin
    rng = MersenneTwister(126)
    cases = [("oblique",te_input()[1]),
             ("normal",te_input(;theta=0f0)[1]),
             ("high_contrast",te_input(;nr=3.5f0,ng=1f0,theta=.6f0)[1]),
             ("uniform",te_input(;nr=1.2f0,ng=1.2f0)[1]),
             ("small",te_input(4)[1]),
             ("scalar",CuArray(reshape(Float32[2],1,1)))]
    for n in (8,17,81)
        B = randn(rng,Float32,n,n)
        push!(cases,("random_$n",CuArray((B+B')/2)))
    end
    for (name,A) in cases
        n = size(A,1)
        k = min(n,19)
        C = Array(A)
        values,V,sweeps = full_vectors(A;k=k)
        D = Float64.(C)
        ref = eigen(Symmetric(D),1:k)
        delta = maximum(abs.(values-ref.values))
        residual = maximum(norm(D*V[:,j]-values[j]*V[:,j]) for j=1:k)
        orth = norm(V'*V-I)
        println("eigen ",name," delta=",delta," residual=",residual," orth=",orth," sweeps=",sweeps)
        @test delta < 1e-4
        @test residual < 2e-4
        @test orth < 2e-4
        @test issorted(values)
        @test Array(A) == C # input must be preserved
        rows = max(1,n÷2-2):min(n,n÷2+2)
        l,v = jacobi(A,k,rows)
        @test Array(l) == Float32.(values)
        @test Array(v) ≈ V[rows,:] atol=1e-6 rtol=1e-6
    end
    A,C = te_input()
    ws = JacobiWorkspace(81,19,32:50)
    jacobi!(ws,A;max_sweeps=1)
    @test_throws ErrorException check_convergence(ws)
    @test_throws ArgumentError JacobiWorkspace(199,19,90:108)
    @test_throws ArgumentError JacobiWorkspace(81,19,1:81)
    @test_throws ArgumentError jacobi!(ws,A;tol=0)
    @test_throws DimensionMismatch jacobi!(ws,CUDA.zeros(Float32,9,9))
    invalid = copy(C)
    invalid[1,1] = NaN32
    @test_throws ErrorException jacobi(CuArray(invalid),19,32:50;max_sweeps=2)
end

@testset "RCWA with experimental eigensolver" begin
    lo,hi = .5f0,2f0
    cutoff_value(w) = eigvals(Symmetric(Float64.(te_input(;wavelength=w)[2])),3:3)[1]
    @test cutoff_value(lo) < 0 < cutoff_value(hi)
    for _ in 1:24
        mid = (lo+hi)/2
        if cutoff_value(mid) < 0
            lo = mid
        else
            hi = mid
        end
    end
    cutoff = (lo+hi)/2
    println("nonuniform cutoff wavelength=",cutoff)
    scenarios = (
        ("oblique",.37f0,1.65f0,1.1f0,.11f0,.71f0),
        ("normal",.37f0,1.65f0,1.1f0,0f0,.71f0),
        ("high_contrast",.37f0,3.5f0,1f0,.6f0,.71f0),
        ("uniform",.37f0,1.2f0,1.2f0,.11f0,.71f0),
        ("near_cutoff_below",.37f0,1.2f0,1.2f0,0f0,1.1999f0),
        ("near_cutoff_above",.37f0,1.2f0,1.2f0,0f0,1.2001f0),
        ("grating_cutoff_below",.37f0,1.65f0,1.1f0,.11f0,cutoff*.9999f0),
        ("grating_cutoff_above",.37f0,1.65f0,1.1f0,.11f0,cutoff*1.0001f0),
    )
    for (name,f,nr,ng,theta,wavelength) in scenarios, Nc in Int32.(0:9)
        args = (1f0,f,.21f0,nr,ng,1f0,1.2f0,wavelength,theta,Int32(40))
        dr,dt = fast_rcwa_TE(args...,Nc;eigensolver=jacobi)
        rc,tc = fast_rcwa_TE(args...,Nc)
        ref_r,ref_t = reference_rcwa(false,args;Nc=Nc)
        r,t = Array(dr),Array(dt)
        delta = max(maximum(abs.(r-ref_r)),maximum(abs.(t-ref_t)))
        cpu_delta = max(maximum(abs.(r-Array(rc))),maximum(abs.(t-Array(tc))))
        println("rcwa ",name," Nc=",Nc," reference_delta=",delta," cpu_delta=",cpu_delta)
        @test all(isfinite,r) && all(isfinite,t)
        @test r ≈ ref_r rtol=5e-4 atol=2e-5
        @test t ≈ ref_t rtol=5e-4 atol=2e-5
        # Float32 MKL is a timing baseline, not the accuracy oracle. Its own
        # error can exceed the custom solver's error at high contrast.
        @test norm(r-Array(rc)) <= norm(Array(rc)-ref_r) + max(2e-5,5e-4*norm(ref_r))
        @test norm(t-Array(tc)) <= norm(Array(tc)-ref_t) + max(2e-5,5e-4*norm(ref_t))
    end
end
