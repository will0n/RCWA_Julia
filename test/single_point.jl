using CUDA, Test, LinearAlgebra

module CpuPoint
include(joinpath(@__DIR__, "..", "cpu", "mkl.jl"))
end
module GpuPoint
include(joinpath(@__DIR__, "..", "cuda", "cuda.jl"))
end
const CPU = CpuPoint.RCWA_MKL
const GPU = GpuPoint.RCWA_CUDA
CUDA.functional() || error("CUDA device required")
CUDA.allowscalar(false)
BLAS.set_num_threads(1)

@testset "CPU IPT" begin
    for T in (Float32,Float64)
        for n in (9,31,81), k in unique((1,min(11,n),n))
            A = Matrix(Symmetric(Diagonal(T.(1:n).^2) + fill(T(0.001),n,n)))
            original = copy(A)
            v,W,used = CPU._ipt_te_modes(A,k)
            @test A == original
            @test v ≈ eigvals(Symmetric(A))[1:k] rtol=1e-5 atol=2e-4
            @test norm(A*W-W*Diagonal(v)) < (T === Float64 ? 1e-8 : 0.1)
            vf,Wf,accepted = CPU._ipt_te_modes(A,k;maxiter=0)
            @test !accepted
            @test vf == CPU._cpu_diffraction_modes(A,k).values
        end
        A = Matrix(Diagonal(T.(1:31)))
        _,_,used = CPU._ipt_te_modes(A,3)
        @test used
        @test !last(CPU._ipt_te_modes(Matrix{T}(I,31,31),3))
        @test !last(CPU._ipt_te_modes(A,31))
        @test_throws ArgumentError CPU._ipt_te_modes(A,32)
        @test_throws ArgumentError CPU._ipt_te_modes(A,3;maxiter=-1)
        for N in (15,40), nc in (1,5,9), angle in (T(0),T(0.11),asin(T(0.71)/T(2)))
            args = (T(1),T(.37),T(.21),T(1.65),T(1.1),T(1),T(1.2),T(.71),angle,N,nc)
            a = CPU.fast_rcwa_TE(args...;eigensolver=:cpu)
            b = CPU.fast_rcwa_TE(args...;eigensolver=:ipt)
            tol = T === Float32 ? 2e-4 : 2e-10
            @test all(isapprox(x,y;rtol=tol,atol=tol) for (x,y) in zip(a,b))
            if T === Float64 && nc == 5
                H = Diagonal([(sin(angle)-i*.71)^2 for i=-N:N]) -
                    CPU._tm_convolution(1.65^2,1.1^2,.37,2N+1)
                vals,U,accepted = CPU._ipt_te_modes(H,2nc+1)
                @test accepted
                @test maximum(norm,eachcol(H*U-U*Diagonal(vals))) <= 1e-10
                @test norm(U'*U-I) <= 1e-9
                @test !last(CPU._ipt_te_modes(H,2nc+1;maxiter=1))
            end
        end
    end
    @test_throws ArgumentError CPU.fast_rcwa_TE(1.,.37,.21,1.65,1.1,1.,1.2,.71,.11,15,5;eigensolver=:bad)
end

@testset "CUDA tiled scalar boundary" begin
    args = (1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,.71f0,.11f0)
    for fn in (GPU.fast_rcwa_TE,GPU.fast_rcwa_TM), nc in (0,1,5,6,9,10,15,16)
        baseline = fn(args...,16,nc;boundary=:cublas)
        auto = fn(args...,16,nc)
        @test all(isapprox(Array(x),Array(y);rtol=5e-4,atol=2e-5) for (x,y) in zip(auto,baseline))
        if nc <= 15
            tiled = fn(args...,16,nc;boundary=:tiled)
            @test all(isapprox(Array(x),Array(y);rtol=5e-4,atol=2e-5) for (x,y) in zip(tiled,baseline))
        else
            @test_throws ArgumentError fn(args...,16,nc;boundary=:tiled)
        end
        @test_throws ArgumentError fn(args...,16,nc;boundary=:bad)
    end
    k = 11
    A = GPU.te_scan_matrices(1f0,.37f0,1.65f0,1.1f0,1f0,[.71f0],[.11f0],16)
    l,W = GPU.te_scan_modes(A,5)
    modes = (vec(l),reshape(W,k,k))
    a = GPU.fast_rcwa_TE(args...,16,5;modes,boundary=:tiled)
    b = GPU.fast_rcwa_TE(args...,16,5;modes,boundary=:cublas)
    @test all(isapprox(Array(x),Array(y);rtol=5e-4,atol=2e-5) for (x,y) in zip(a,b))
    @test_throws ErrorException GPU.fast_rcwa_TE(args...,16,5;
        modes=(vec(l),CUDA.zeros(Float32,k,k)),boundary=:tiled)
    @test_throws ErrorException GPU.fast_rcwa_TE(args...,16,5;
        modes=(CUDA.fill(NaN32,k),reshape(W,k,k)),boundary=:tiled)
end
