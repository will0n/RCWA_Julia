using Test
using LinearAlgebra
using CUDA

include(joinpath(@__DIR__, "..", "rcwa_CUDA.jl"))

include(joinpath(@__DIR__, "reference_rcwa.jl"))
include(joinpath(@__DIR__, "tm_reference.jl"))

@testset "Outgoing square root" begin
    @test sqrt_m(4f0) === ComplexF32(2, 0)
    @test sqrt_m(-4f0) === ComplexF32(-0f0, -2f0)
    @test sqrt_m(0f0) === ComplexF32(0, 0)
end

# A missing/broken GPU is a test failure, never a silently skipped GPU suite.
CUDA.functional() || error("A functional CUDA device is required")
CUDA.allowscalar(false)

@testset "RCWA CUDA versus Float64 reference" begin
    cases = (
        # Uniform medium: no reflection, unit transmission.
        (1f0, .37f0, .21f0, 1.2f0, 1.2f0, 1.2f0, 1.2f0, .71f0, .13f0, Int32(4)),
        # Nonuniform grating at oblique incidence, with propagating/evanescent orders.
        (1f0, .37f0, .21f0, 1.65f0, 1.1f0, 1f0, 1.2f0, .71f0, .11f0, Int32(4)),
        # Zero depth reduces to a single interface.
        (1f0, .37f0, 0f0, 1.65f0, 1.1f0, 1f0, 1.2f0, .71f0, .11f0, Int32(4)),
        # Smallest supported matrix.
        (1f0, .37f0, .21f0, 1.65f0, 1.1f0, 1f0, 1.2f0, .71f0, .11f0, Int32(0)),
    )
    for (case_id, args) in enumerate(cases), tm in (false, true)
        full_fn = tm ? rcwa_TM : rcwa_TE
        fast_fn = tm ? fast_rcwa_TM : fast_rcwa_TE
        N = args[end]
        for count in (nothing, unique(Int32[N, min(N, 2)])...)
            @testset "case=$case_id tm=$tm Nc=$count" begin
                dr, dt = isnothing(count) ? full_fn(args...) : fast_fn(args..., count)
                CUDA.synchronize()
                @test dr isa CuArray{Float32,1}
                @test dt isa CuArray{Float32,1}
                r, t = Array(dr), Array(dt)
                ref_r, ref_t = tm ? tm_reference(args; Nc=something(count,N),factorization=:li) :
                                    reference_rcwa(false, args; Nc=count)
                @test length(r) == length(t) == length(ref_r)
                @test all(isfinite, r) && all(isfinite, t)
                @test r ≈ ref_r rtol=5e-4 atol=2e-5
                @test t ≈ ref_t rtol=5e-4 atol=2e-5
                if isnothing(count) || count == N
                    @test sum(r)+sum(t) ≈ 1 atol=3e-4
                end
                if case_id == 1
                    @test sum(r) ≈ 0 atol=2e-5
                    @test sum(t) ≈ 1 atol=3e-4
                end
            end
        end
    end
end
