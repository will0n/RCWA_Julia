_cpu_diffraction_modes(H) = eigen(Symmetric(H))
_cpu_diffraction_modes(H,k) = eigen(Symmetric(H),1:k)

function sqrt_m(x::T) where {T<:AbstractFloat}
    # always return Complex{T}, type-stable
    if x >= zero(T)
        return complex(sqrt(x), zero(T))
    else
        # sqrt of negative real: 0 + sqrt(-x)im, choose sign by your convention
        return -complex(zero(T), sqrt(-x))
    end
end

"""
    rcwa_TE(p::T, f::T, d::T, nr::T, ng::T,
    n1::T, n2::T, λ::T, θ::T, N::Integer)

    p for period, f for fill factor, d for depth
    nr,ng,n1,n2 for refractive indices of ridge, groove, incident and output sides
    λ for incident wavelength, θ for incident angle, N for max diffraction order
    unit of p, d, λ should be same
"""
function rcwa_TE(p::T, f::T, d::T, nr::T, ng::T,
    n1::T, n2::T, λ::T, θ::T, N::Integer) where {T<:AbstractFloat}

    N >= 0 || throw(ArgumentError("N must be nonnegative"))
    M = 2*N+1 #total number of diffraction orders
    ind0 = N+1 #index of the 0th order
    k0 = 2*pi/λ
    eps0 = nr^2*f + ng^2*(1-f)
    Eps = [(nr^2-ng^2) * sinc(f*i) * f for i=1:(2*N)]
    E = SymmetricToeplitz([[eps0];Eps])
    kx = [n1 * sin(θ) - i * (λ/p) for i=-N:N]
    kx_2 = kx.^2
    KX_2 = Diagonal(kx.^2)
    A = KX_2 - E
    qsqr,W = _cpu_diffraction_modes(A);
    q = sqrt.(complex.(qsqr))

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
    vt = 1.0im*(nc + @views y1[ind0])
    VD = complex.(zeros(2*M))
    VD[ind0] = vt
    VC = AA \ VD #solve A*VC = VD
    Vinc = complex.(zeros(M))
    Vinc[ind0] = complex(1.0)
    WX = W*X
    VT = [WX W]*VC
    VR = [W WX]*VC - Vinc
    DR::Array{Float64} = abs2.(VR) .* real(y1./nc)
    DT::Array{Float64} = abs2.(VT) .* real(y2./nc)
    return DR,DT
end

function rcwa_TM(p::T, f::T, d::T, nr::T, ng::T,
    n1::T, n2::T, λ::T, θ::T, N::Integer) where {T<:AbstractFloat}

    N >= 0 || throw(ArgumentError("N must be nonnegative"))
    M = 2*N+1 #total number of diffraction orders
    ind0 = N+1 #index of the 0th order
    k0 = 2*pi/λ
    ieps0 = 1/nr^2*f + 1/ng^2*(1-f)
    iEps = [(1/nr^2-1/ng^2) * sinc(f*i) * f for i=1:(2*N)]
    P = SymmetricToeplitz([[ieps0];iEps])
    eps0 = nr^2*f + ng^2*(1-f)
    Eps = [(nr^2-ng^2) * sinc(f*i) * f for i=1:(2*N)]
    E = SymmetricToeplitz([[eps0];Eps])
    chol = cholesky(E)
    L = chol.L
    U = chol.U
    kx = [n1 * sin(θ) - i * (λ/p) for i=-N:N]
    kx_2 = kx.^2
    KX = Diagonal(kx)
    EB = U*(KX*P*KX - I)*L
    qsqr,W0 = _cpu_diffraction_modes(EB);
    W = L*W0
    q = sqrt.(complex.(qsqr))
    Q = Diagonal(q)
    V = (U\W0)*Q
    X = Diagonal(exp.(-k0*d.*q))
    #y1 = map(sqrt_m, n1^2 .- kx_2)./n1^2
    y1 = sqrt_m.(n1^2 .- kx_2) ./ n1^2
    Y1 = Diagonal(y1)
    #y2 = map(sqrt_m, n2^2 .- kx_2)./n2^2
    y2 = sqrt_m.(n2^2 .- kx_2) ./ n2^2
    Y2 = Diagonal(y2)
    Y1W = 1.0im.*(Y1*W)
    M1 = Y1W + V
    M2 = (Y1W - V)*X
    Y2W = 1.0im.*(Y2*W)
    M3 = (Y2W - V)*X
    M4 = Y2W + V

    AA = [[M1 M2]; [M3 M4]]
    vt = 1.0im*(cos(θ)/n1 + @views y1[ind0])
    VD = complex.(zeros(2*M))
    VD[ind0] = vt
    VC = AA \ VD #solve A*VC = VD
    Vinc = complex.(zeros(M))
    Vinc[ind0] = complex(1.0)
    WX = W*X
    VT = [WX W]*VC
    VR = [W WX]*VC - Vinc
    nci = n1/cos(θ)
    DR::Array{Float64} = abs2.(VR) .* real(y1.*nci)
    DT::Array{Float64} = abs2.(VT) .* real(y2.*nci)
    return DR,DT
end

function fast_rcwa_TE(p::T, f::T, d::T, nr::T, ng::T,
    n1::T, n2::T, λ::T, θ::T, N::Integer, Nc::Integer) where {T<:AbstractFloat}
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
    qsqr,W = _cpu_diffraction_modes(A,M);
    q = sqrt.(complex.(qsqr))

    W = W[ind0-Nc:ind0+Nc,:]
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

function fast_rcwa_TM(p::T, f::T, d::T, nr::T, ng::T,
    n1::T, n2::T, λ::T, θ::T, N::Integer, Nc::Integer) where {T<:AbstractFloat}
    0 <= Nc <= N || throw(ArgumentError("expected 0 <= Nc <= N"))
    ind0 = N+1 #index of the 0th order
    k0 = 2*pi/λ
    ieps0 = 1/nr^2*f + 1/ng^2*(1-f)
    iEps = [(1/nr^2-1/ng^2) * sinc(f*i) * f for i=1:(2*N)]
    P = SymmetricToeplitz([[ieps0];iEps])
    eps0 = nr^2*f + ng^2*(1-f)
    Eps = [(nr^2-ng^2) * sinc(f*i) * f for i=1:(2*N)]
    E = SymmetricToeplitz([[eps0];Eps])
    chol = cholesky(E)
    L = chol.L
    U = chol.U
    kx = [n1 * sin(θ) - i * (λ/p) for i=-N:N]
    kx_2a = kx.^2
    KX = Diagonal(kx)
    EB = U*(KX*P*KX - I)*L
    M = 2*Nc+1 #total number of diffraction orders
    qsqr,W0 = _cpu_diffraction_modes(EB,M)
    # This CPU approximation restricts the transformed basis before recovering W.
    W0 = W0[ind0-Nc:ind0+Nc,:]
    LL = LowerTriangular(L[1:M,1:M])
    UU = UpperTriangular(U[1:M,1:M])
    W = LL*W0
    q = sqrt.(complex.(qsqr))
    kx_2 = @views kx_2a[(ind0-Nc):(ind0+Nc)]
    ind0 = Nc+1 #new index of the 0th order

    Q = Diagonal(q)
    V = (UU\W0)*Q
    X = Diagonal(exp.(-k0*d.*q))
    y1 = map(sqrt_m, n1^2 .- kx_2)./n1^2
    Y1 = Diagonal(y1)
    y2 = map(sqrt_m, n2^2 .- kx_2)./n2^2
    Y2 = Diagonal(y2)
    Y1W = 1.0im.*(Y1*W)
    M1 = Y1W + V
    M2 = (Y1W - V)*X
    Y2W = 1.0im.*(Y2*W)
    M3 = (Y2W - V)*X
    M4 = Y2W + V

    AA = [[M1 M2]; [M3 M4]]
    vt = 1.0im*(cos(θ)/n1 + @views y1[ind0])
    VD = complex.(zeros(2*M))
    VD[ind0] = vt
    VC = AA \ VD #solve A*VC = VD
    Vinc = complex.(zeros(M))
    Vinc[ind0] = complex(1.0)
    WX = W*X
    VT = [WX W]*VC
    VR = [W WX]*VC - Vinc
    nci = n1/cos(θ)
    DR::Array{Float64} = abs2.(VR) .* real(y1.*nci)
    DT::Array{Float64} = abs2.(VT) .* real(y2.*nci)
    return DR,DT
end
