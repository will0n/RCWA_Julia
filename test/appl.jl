using Test, LinearAlgebra
include(joinpath(@__DIR__, "..", "rcwa_appl.jl"))
include("cpu_solver.jl")

@testset "Paired Apple scans with shared geometry" begin
    for T in (Float32,Float64)
        p = T.((1,.37,.21,1.65,1.1,1,1.2))
        w,a = T[.71,.72,.71],T[.11,-.13,.11]
        tol = T === Float32 ? 2e-4 : 1e-10
        for (N,k) in ((0,0),(8,3),(8,8),(40,5)), factor in (:te,:li,:strict,:direct_p)
            te = factor === :te
            fn = te ? fast_rcwa_TE : fast_rcwa_TM
            kw = te ? (;) : (;factorization=factor)
            r,t = fn(p...,w,a,Int32(N),k;workers=min(2,Threads.nthreads()),kw...)
            @test size(r)==size(t)==(2k+1,3)
            @test r[:,1]==r[:,3] && t[:,1]==t[:,3]
            for i in 1:2
                args = (p...,w[i],a[i],N)
                rr,tt = te ? reference_rcwa(false,args;Nc=k) : tm_reference(args;Nc=k,factorization=factor)
                @test r[:,i] ≈ rr atol=tol rtol=0
                @test t[:,i] ≈ tt atol=tol rtol=0
                if !te
                    @test fn(args...,k;kw...) == (r[:,i],t[:,i])
                end
            end
        end
        @test rcwa_TM(p...,w,a,4) == fast_rcwa_TM(p...,w,a,4,4;factorization=:li)
        @test rcwa_TE(p...,w,a,4) == fast_rcwa_TE(p...,w,a,4,4)
        @test rcwa_TM(p...,w[1],a[1],4;factorization=:li) == fast_rcwa_TM(p...,w[1],a[1],4,4;factorization=:li)
        @test_throws DimensionMismatch fast_rcwa_TM(p...,w,a[1:1],8,3)
        @test_throws ArgumentError fast_rcwa_TM(p...,w,a,8,3;factorization=:bad)
        @test_throws ArgumentError fast_rcwa_TE(p...,w,a,8,3;workers=0)
        @test_throws ArgumentError fast_rcwa_TE(p...,w,a,8,9)
    end
end

@testset "Float32 low-mode accuracy and conditioning" begin
    p = (1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0)
    w = collect(range(.68f0,.74f0;length=32))
    a = fill(.11f0,length(w))
    err(x,y) = maximum(maximum(abs,r-s) for (r,s) in zip(x,y))
    for fn in (fast_rcwa_TE,fast_rcwa_TM), (N,k) in ((20,5),(40,2),(40,5),(40,8),(40,40))
        reference = fn(Float64.(p)...,Float64.(w),Float64.(a),N,k)
        result = fn(p...,w,a,N,k;workers=min(4,Threads.nthreads()))
        @test err(result,reference) < 4e-6
    end
    # Zero contrast creates exact pairs at normal incidence. Also check
    # negative incidence and larger index contrast outside the timing grid.
    for fn in (fast_rcwa_TE,fast_rcwa_TM), nr in (1.1f0,2.6f0)
        g = (1f0,.43f0,.28f0,nr,1.1f0,1f0,1.2f0)
        ws,as = Float32[.67,.71,.74],Float32[0,-.19,.08]
        ref = fn(Float64.(g)...,Float64.(ws),Float64.(as),40,5)
        @test err(fn(g...,ws,as,40,5),ref) < 2e-5
    end
    for fn in (fast_rcwa_TE,fast_rcwa_TM)
        args = (p...,.71f0,.11f0)
        @test err(fn(args...,40,5),fn(Float64.(args)...,40,5)) < 1e-5
    end
end
