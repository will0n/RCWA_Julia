using Test
using LinearAlgebra
using CUDA

include(joinpath(@__DIR__, "..", "rcwa_CUDA.jl"))

# Independent Float64 CPU reference, retaining dense diagonal products and
# separate solves so the optimized GPU operations are checked numerically.
function reference_rcwa(tm, args; Nc=nothing)
    p, f, d, nr, ng, n1, n2, wavelength, theta = Float64.(args[1:9])
    N = Int(args[10])
    full_size = 2N + 1
    coeff = [nr^2*f + ng^2*(1-f);
             [(nr^2-ng^2)*sinc(f*i)*f for i in 1:2N]]
    E = [coeff[abs(i-j)+1] for i in 1:full_size, j in 1:full_size]
    kx = n1*sin(theta) .- collect(-N:N)*(wavelength/p)
    K = Diagonal(kx)
    A = tm ? E*K*(E\K)-E : K*K-E
    count = isnothing(Nc) ? N : Int(Nc)
    m = 2count + 1
    modes = if tm
        eigen(A)
    elseif isnothing(Nc)
        eigen(Symmetric(A))
    else
        eigen(Symmetric(A), 1:m)
    end
    rows = (N+1-count):(N+1+count)
    q = sqrt.(complex.(modes.values[1:m]))
    W = modes.vectors[rows, 1:m]
    Q = Diagonal(q)
    V = tm ? (E[1:m, 1:m]\W)*Q : W*Q
    X = Diagonal(exp.(-2pi/wavelength*d .* q))
    outgoing_sqrt(x) = x >= 0 ? complex(sqrt(x)) : -sqrt(complex(x))
    y1 = outgoing_sqrt.(n1^2 .- kx[rows].^2)
    y2 = outgoing_sqrt.(n2^2 .- kx[rows].^2)
    if tm
        y1 ./= n1^2
        y2 ./= n2^2
    end
    Y1W, Y2W = im*Diagonal(y1)*W, im*Diagonal(y2)*W
    AA = [Y1W+V (Y1W-V)*X; (Y2W-V)*X Y2W+V]
    nc = tm ? cos(theta)/n1 : n1*cos(theta)
    rhs = zeros(ComplexF64, 2m)
    rhs[count+1] = im*(nc+y1[count+1])
    VC = AA\rhs
    incident = zeros(ComplexF64, m)
    incident[count+1] = 1
    VT = [W*X W]*VC
    VR = [W W*X]*VC-incident
    return abs2.(VR).*real.(y1/nc), abs2.(VT).*real.(y2/nc)
end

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
                ref_r, ref_t = reference_rcwa(tm, args; Nc=count)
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
