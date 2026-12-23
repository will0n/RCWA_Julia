# Standalone CPU checks for rcwa_MKL.jl.
using Test, LinearAlgebra
include(joinpath(@__DIR__, "..", "rcwa_MKL.jl"))
include(joinpath(@__DIR__, "reference_rcwa.jl"))
include(joinpath(@__DIR__, "tm_reference.jl"))

@testset "MKL single-layer solvers" begin
    for T in (Float32,Float64), IT in (Int32,Int)
        tol = T === Float32 ? 8e-5 : 2e-10
        for (N,nc,f,d,nr,ng,theta) in (
                (40,5,.37,.21,1.65,1.1,.11),
                (4,4,.37,.21,1.65,1.1,.11),
                (4,2,.5,.21,1.2,1.2,0.),
                (4,2,.37,0.,1.65,1.1,-.11),
                (0,0,.37,.21,1.65,1.1,0.))
            args = (T(1),T(f),T(d),T(nr),T(ng),T(1),T(1.2),
                    T(.71),T(theta),IT(N))
            r,t = fast_rcwa_TE(args...,IT(nc))
            rr,tt = reference_rcwa(false,args;Nc=nc)
            @test r ≈ rr rtol=5e-4 atol=tol
            @test t ≈ tt rtol=5e-4 atol=tol
            if N <= 4
                r,t = rcwa_TE(args...)
                rr,tt = reference_rcwa(false,args)
                @test r ≈ rr rtol=5e-4 atol=tol
                @test t ≈ tt rtol=5e-4 atol=tol
            end
            for factor in (:li,:strict,:direct_p)
                rr,tt = tm_reference(args;Nc=nc,factorization=factor)
                r,t = fast_rcwa_TM(args...,IT(nc);factorization=factor)
                @test r ≈ rr rtol=5e-4 atol=tol
                @test t ≈ tt rtol=5e-4 atol=tol
                if nc == N
                    r,t = rcwa_TM(args...;factorization=factor)
                    @test r ≈ rr rtol=5e-4 atol=tol
                    @test t ≈ tt rtol=5e-4 atol=tol
                end
            end
            rr,tt = tm_reference(args;Nc=nc,factorization=:li)
            r,t = fast_rcwa_TM(args...,IT(nc))
            @test r ≈ rr rtol=5e-4 atol=tol
            @test t ≈ tt rtol=5e-4 atol=tol
            if nc == N
                r,t = rcwa_TM(args...)
                @test r ≈ rr rtol=5e-4 atol=tol
                @test t ≈ tt rtol=5e-4 atol=tol
            end
        end
    end
end

@testset "MKL modes and correlation" begin
    for T in (Float32,Float64), IT in (Int32,Int)
        p,f,nr,ng,n1,n2,wave,theta = T.((1,.37,1.65,1.1,1,1.2,.71,.11))
        q,W = modes_TE(p,f,nr,ng,n1,n2,wave,theta,IT(-3),IT(3))
        @test all(isfinite,q) && all(isfinite,W)
        @test all(x -> isapprox(norm(x),1;atol=2e-5),eachcol(W))
        # A non-centered order range exercises the physical order offsets.
        orders = -2:4
        n = length(orders)
        E = [i==j ? nr^2*f+ng^2*(1-f) :
             (nr^2-ng^2)*f*sinc(f*(i-j)) for i in 1:n,j in 1:n]
        P = [i==j ? f/nr^2+(1-f)/ng^2 :
             (inv(nr^2)-inv(ng^2))*f*sinc(f*(i-j)) for i in 1:n,j in 1:n]
        K = Diagonal(n1*sin(theta) .- collect(orders)*(wave/p))
        for factor in (:li,:strict,:direct_p)
            q,W = modes_TM(p,f,nr,ng,n1,n2,wave,theta,IT(-2),IT(4);
                           factorization=factor)
            A = factor == :li ? P\(K*(E\K)-I) :
                factor == :strict ? E*(K*(E\K)-I) : E*(K*P*K-I)
            @test all(isfinite,q) && all(isfinite,W)
            @test norm(A*W+W*Diagonal(q.^2))/max(norm(A*W),1) < 3e-4
            @test maximum(abs.(diag(W'*P*W).-1)) < 3e-4
        end
        q,W = modes_TM(p,f,nr,ng,n1,n2,wave,theta,IT(-2),IT(4))
        A = P\(K*(E\K)-I)
        @test all(isfinite,q) && all(isfinite,W)
        @test norm(A*W+W*Diagonal(q.^2))/max(norm(A*W),1) < 3e-4
        @test maximum(abs.(diag(W'*P*W).-1)) < 3e-4
        x = Complex{T}.(1:7) .+ im .* Complex{T}.(7:-1:1)
        y = reverse(x)
        expected = [sum((x[i]*conj(y[i-k]) for i in 1:7 if 1 <= i-k <= 7);
                        init=zero(eltype(x))) for k in -3:3]
        @test xcorr_centered(x,y,IT(-3),IT(3)) ≈ expected rtol=2e-6
        for (lo,hi) in ((1,4),(0,0),(-2,3))
            q,W = modes_TM(p,f,nr,ng,n1,n2,wave,theta,IT(lo),IT(hi))
            @test length(q) == hi-lo+1
            @test all(isfinite,W)
        end
    end
end

@testset "Invalid TM arguments" begin
    args = (1.,.37,.21,1.65,1.1,1.,1.2,.71,.11,4)
    @test_throws ArgumentError fast_rcwa_TM(args...,5)
    @test_throws ArgumentError fast_rcwa_TM(args...,2;factorization=:unknown)
    @test_throws ArgumentError rcwa_TM(args...;factorization=:unknown)
    @test_throws ArgumentError modes_TM(args[1],args[2],args[4:9]...,-2,2;
                                        factorization=:unknown)
end
