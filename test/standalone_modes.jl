using Test, LinearAlgebra, CUDA

module ModeCPU
include(joinpath(@__DIR__, "..", "cpu", "mkl.jl"))
end
module ModeGPU
include(joinpath(@__DIR__, "..", "cuda", "cuda.jl"))
end
const MC = ModeCPU.RCWA_MKL
const MG = ModeGPU.RCWA_CUDA
CUDA.functional() || error("CUDA device required")
CUDA.allowscalar(false)
BLAS.set_num_threads(1)

function check_modes(model, T, lo, hi, count, solver, factor)
    p,f,nr,ng,n1,n2,w,theta = T.((600,.5,1.457,1,1,1.457,632.8,0.55))
    args = (p,f,nr,ng,n1,n2,w,theta,lo,hi)
    tm = factor !== :te
    fn = tm ? model.modes_TM : model.modes_TE
    opts = tm ? (;factorization=factor) : (;)
    q,V = fn(args...;nmodes=count,eigensolver=solver,opts...)
    if model === MG
        @test q isa CuArray && V isa CuArray
    end
    q,W = ComplexF64.(Array(q)),Float64.(Array(V))
    n = hi-lo+1
    @test size(W) == (n,count)
    @test length(q) == count
    @test all(isfinite,q) && all(isfinite,W)
    p,f,nr,ng,n1,n2,w,theta = Float64.((p,f,nr,ng,n1,n2,w,theta))
    E = MC._tm_convolution(nr^2,ng^2,f,n)
    P = MC._tm_convolution(inv(nr^2),inv(ng^2),f,n)
    K = Diagonal(n1*sin(theta) .- collect(lo:hi).*(w/p))
    A = factor === :te ? Matrix(K^2-E) :
        factor === :li ? P \ (K*(E\K)-I) :
        factor === :strict ? E*(K*(E\K)-I) : E*(K*P*K-I)
    vals = real.(-q.^2)
    tol = T === Float32 ? 5e-4 : 2e-9
    @test norm(A*W-W*Diagonal(vals))/max(norm(A*W),1) < tol
    metric = tm ? W'*P*W : W'*W
    @test maximum(abs,diag(metric).-1) < 10tol
    if factor in (:strict,:direct_p)
        metric = W'*(E\W)
        metric = metric ./ sqrt.(diag(metric)*diag(metric)')
    end
    @test norm(metric-I) < 10tol
    reference = sort(real.(eigvals(A)))[1:count]
    @test maximum(abs,vals-reference) < 10tol
end

@testset "Standalone modal interfaces" begin
    for model in (MC,MG), fn in (model.modes_TE,model.modes_TM)
        a = (600.,.5,1.457,1.,1.,1.457,632.8,asin(632.8/1200))
        q,W = map(Array,fn(a...,Int32(-15),Int32(15)))
        kw = fn === model.modes_TM ? (;factorization=:li) : (;)
        q2,W2 = map(Array,fn(a...,-15,15;nmodes=31,eigensolver=:cpu,kw...))
        @test q ≈ q2 && W ≈ W2
        @test size(W) == (31,31)
        @test all(x -> real(x)>=0 && imag(x)>=0,q)
        check_modes(model,Float32,-41,41,4,:auto,fn===model.modes_TM ? :li : :te)
    end
    for factor in (:te,:li)
        check_modes(MG,Float32,-40,40,7,:jacobi,factor)
        check_modes(MG,Float32,-40,40,81,:jacobi,factor)
    end
    check_modes(MG,Float32,-40,40,7,:ipt,:te)
    check_modes(MC,Float64,-40,40,7,:ipt,:te)
    check_modes(MC,Float64,-8,9,4,:ipt,:te)
    for T in (Float32,Float64), factor in (:te,:li,:strict,:direct_p),
        (lo,hi,count) in ((-7,7,15),(-7,7,7),(-4,5,4),(1,7,1))
        for solver in (:cpu,:auto)
            check_modes(MC,T,lo,hi,count,solver,factor)
        end
        if T === Float32
            check_modes(MG,T,lo,hi,count,:cpu,factor)
            check_modes(MG,T,lo,hi,count,:auto,factor)
            if isodd(hi-lo+1) && isodd(count)
                check_modes(MG,T,lo,hi,count,:jacobi,factor)
                factor === :te && check_modes(MG,T,lo,hi,count,:ipt,factor)
            end
        end
    end
    for model in (MC,MG), fn in (model.modes_TE,model.modes_TM)
        a = (1f0,.37f0,1.65f0,1.1f0,1f0,1.2f0,.71f0,.11f0)
        @test_throws ArgumentError fn(a...,2,-2)
        @test_throws ArgumentError fn(a...,-2,2;nmodes=0)
        @test_throws ArgumentError fn(a...,-2,2;nmodes=6)
        @test_throws ArgumentError fn(a...,-2,2;eigensolver=:bad)
    end
end

@testset "Standalone input limits and paired columns" begin
    a=(600f0,.5f0,1.457f0,1f0,1f0,1.457f0,632.8f0,asin(632.8f0/1200))
    for model in (MC,MG), fn in (model.modes_TE,model.modes_TM)
        for idx in 1:8
            @test_throws ArgumentError fn(Base.setindex(a,NaN32,idx)...,-5,5)
        end
    end
    for fn in (MG.modes_TE,MG.modes_TM)
        @test_throws ArgumentError fn(a...,-41,41;eigensolver=:jacobi)
        @test_throws ArgumentError fn(Float64.(a)...,-10,10;eigensolver=:jacobi)
        @test_throws ArgumentError fn(Base.setindex(a,Inf32,8)...,-10,10;eigensolver=:jacobi)
    end
    @test_throws ArgumentError MG.modes_TM(a...,-7,7;eigensolver=:ipt)
    @test_throws ArgumentError MG.modes_TE(a...,-7,8;eigensolver=:ipt,nmodes=6)
    @test_throws ArgumentError MG.modes_TE(a...,-40,40;eigensolver=:ipt,nmodes=20)
    for (N,k) in ((2,2),(2,4),(15,6),(40,2),(40,18))
        check_modes(MG,Float32,-N,N,k,:ipt,:te)
        for t in (a[end],-a[end])
            args = Base.setindex(a,t,8)
            q,W = MG.modes_TE(args...,-N,N;nmodes=k,eigensolver=:ipt)
            q1,W1 = MG.modes_TE(args...,-N,N;nmodes=k+1,eigensolver=:ipt)
            @test Array(q)==Array(q1)[1:k]
            @test size(W)==(2N+1,k)
            U,V = Array(W),Array(W1)[:,1:k]
            @test norm(U*U'-V*V') < 1e-5
        end
    end
end
