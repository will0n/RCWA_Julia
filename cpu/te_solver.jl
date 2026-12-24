_cpu_diffraction_modes(H,k) = k == size(H,1) ? eigen(Symmetric(H)) : eigen(Symmetric(H),1:k)
_te_point_modes(A,k,::Val{:cpu}) = _cpu_diffraction_modes(A,k)
_te_point_modes(A,k,::Val{S}) where S = throw(ArgumentError("unknown TE eigensolver $S"))

function sqrt_m(x::T) where {T<:AbstractFloat}
    # always return Complex{T}, type-stable
    if x >= zero(T)
        return complex(sqrt(x), zero(T))
    else
        # sqrt of negative real: 0 + sqrt(-x)im, choose sign by your convention
        return -complex(zero(T), sqrt(-x))
    end
end

function fast_rcwa_TE(p::T, f::T, d::T, nr::T, ng::T,
    n1::T, n2::T, λ::T, θ::T, N::Integer, Nc::Integer;
    eigensolver=:cpu) where {T<:AbstractFloat}
    0 <= Nc <= N || throw(ArgumentError("expected 0 <= Nc <= N"))

    ind0 = N+1 #index of the 0th order
    k0 = 2*pi/λ
    eps0 = nr^2*f + ng^2*(1-f)
    Eps = [(nr^2-ng^2) * sinc(f*i) * f for i=1:(2*N)]
    E = SymmetricToeplitz([[eps0];Eps])
    kx = [n1 * sin(θ) - i * (λ/p) for i=-N:N]
    kx_2a = kx.^2
    KX_2 = Diagonal(kx_2a)
    A = KX_2 - E
    M = 2*Nc+1 #total number of diffraction orders
    qsqr,W = _te_point_modes(A,M,Val(eigensolver))
    q = sqrt.(complex.(qsqr))

    if Nc != N
        W = W[ind0-Nc:ind0+Nc,:]
    end
    kx_2 = @views kx_2a[(ind0-Nc):(ind0+Nc)]
    ind0 = Nc+1 #new index of the 0th order

    Q = Diagonal(q)
    V = W*Q
    X = Diagonal(exp.(-k0*d.*q))
    y1 = map(sqrt_m, n1^2 .- kx_2)
    Y1 = Diagonal(y1)
    y2 = map(sqrt_m, n2^2 .- kx_2)
    Y2 = Diagonal(y2)
    Y1W = 1.0im.*(Y1*W)
    M1 = Y1W + V
    M2 = (Y1W - V)*X
    Y2W = 1.0im.*(Y2*W)
    M3 = (Y2W - V)*X
    M4 = Y2W + V

    AA = [[M1 M2]; [M3 M4]]
    nc = n1*cos(θ)
    vt = 1.0im*(nc + y1[ind0])
    VD = complex.(zeros(2*M))
    VD[ind0] = vt
    VC = AA \ VD #solve A*VC = VD
    Vinc = zeros(M)
    Vinc[ind0] = complex(1.0)
    WX = W*X
    VT = [WX W]*VC
    VR = [W WX]*VC - Vinc
    DR::Array{Float64} = abs2.(VR) .* real(y1./nc)
    DT::Array{Float64} = abs2.(VT) .* real(y2./nc)
    return DR,DT
end
