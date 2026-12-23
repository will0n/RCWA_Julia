using LinearAlgebra
using ToeplitzMatrices: SymmetricToeplitz
using MKL

const _TM_MODE_DEFAULT = :li
Base.include(@__MODULE__, joinpath(@__DIR__, "common/tm_geometry.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "common/cpu_modes.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "common/cpu_solver.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "common/cpu_grid.jl"))

"Full-order TM diffraction. The default uses Li's inverse rule."
function rcwa_TM(p::T, f::T, d::T, nr::T, ng::T,
                 n1::T, n2::T, λ::T, θ::T, N::Integer;
                 factorization=:li) where {T<:AbstractFloat}
    fast_rcwa_TM(p,f,d,nr,ng,n1,n2,λ,θ,N,N;factorization)
end

"""
    fast_rcwa_TM(..., N, Nc; factorization=:li)

Use :li, :strict or :direct_p as in the CUDA solver. Return Float64 efficiencies
for orders -Nc:Nc, keeping all 2N+1 harmonics in the eigenproblem.
"""
function fast_rcwa_TM(p::T, f::T, d::T, nr::T, ng::T,
                      n1::T, n2::T, λ::T, θ::T, N::Integer, Nc::Integer;
                      factorization=:li) where {T<:AbstractFloat}
    0 <= Nc <= N || throw(ArgumentError("expected 0 <= Nc <= N"))
    isfinite(n2) && n2 > 0 && isfinite(d) || throw(ArgumentError("invalid output index or depth"))
    N,Nc = Int(N),Int(Nc)
    k = 2Nc+1
    rows = (N+1-Nc):(N+1+Nc)
    # Match the CUDA MKL backend's Float64 modal solve and keep the CPU
    # boundary calculation in double precision, including for Float32 inputs.
    p,f,d,nr,ng,n1,n2,λ,θ = Float64.((p,f,d,nr,ng,n1,n2,λ,θ))
    vals,W,L,P,kx = _cpu_tm_modes(p,f,nr,ng,n1,λ,θ,-N:N,rows,factorization)
    if factorization == :li
        EW = P[rows,rows]*W
    else
        # E is Toeplitz: its leading and central k×k principal blocks coincide.
        Lc = LowerTriangular(L[1:k,1:k])
        EW = Lc' \ (Lc \ W)
    end
    q = sqrt.(complex.(vals))
    V = EW .* transpose(q)
    x = exp.((-2π*d/λ) .* q)
    y1 = sqrt_m.(n1^2 .- kx.^2) ./ n1^2
    y2 = sqrt_m.(n2^2 .- kx.^2) ./ n2^2
    A,B = (im .* y1) .* W, (im .* y2) .* W
    system = [A+V (A-V).*transpose(x); (B-V).*transpose(x) B+V]
    nc = cos(θ)/n1
    rhs = zeros(ComplexF64,2k)
    rhs[Nc+1] = im*(nc+y1[Nc+1])
    ldiv!(lu!(system),rhs)
    a,b = view(rhs,1:k),view(rhs,k+1:2k)
    vt = W*(x.*a .+ b)
    vr = W*(a .+ x.*b)
    vr[Nc+1] -= 1
    return abs2.(vr).*real.(y1./nc), abs2.(vt).*real.(y2./nc)
end
