using LinearAlgebra
using ToeplitzMatrices: SymmetricToeplitz
using MKL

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
    qsqr,W = eigen(Symmetric(A));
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
    qsqr,W0 = eigen(Symmetric(EB));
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
    qsqr,W = eigen(Symmetric(A), 1:M);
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
    qsqr,W0 = eigen(Symmetric(EB), 1:M)
    # This MKL approximation restricts the transformed basis before recovering W.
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

function modes_TE(p::T, f::T, nr::T, ng::T,
    n1::T, n2::T, λ::T, θ::T, O1::Integer, O2::Integer) where {T<:AbstractFloat}

    M = O2-O1+1 #total number of diffraction orders
    k0 = 2*pi/λ
    eps0 = nr^2*f + ng^2*(1-f)
    Eps = [(nr^2-ng^2) * sinc(f*i) * f for i=1:(M-1)]
    E = SymmetricToeplitz([[eps0];Eps])
    kx = [n1 * sin(θ) - i * (λ/p) for i=O1:O2]
    kx_2 = kx.^2
    KX_2 = Diagonal(kx.^2)
    A = KX_2 - E
    qsqr,w = eigen(Symmetric(A));
    q = sqrt.(complex.(-qsqr))
    for i = 1:M
        s = norm(@views(w[:,i]))
        w[:,i] ./= s
    end
    return q,w
end

function xcorr_centered(x::AbstractVector{T}, y::AbstractVector{T}, o1::Integer, o2::Integer) where T
    # 1. 物理长度检查
    o1, o2 = Int(o1), Int(o2)
    L = o2 - o1 + 1
    @assert length(x) == L && length(y) == L "Input vectors must have length o2 - o1 + 1"

    # 2. 结果向量，长度也是 L (对应 k 从 o1 到 o2)
    out = Vector{T}(undef, L)

    # 3. 遍历结果数组的物理下标 idx (1 -> L)
    @inbounds for idx in 1:L
        # 将物理下标 idx 映射回逻辑滞后 k
        # idx=1 对应 k=o1; idx=L 对应 k=o2
        k = o1 + (idx - 1)

        # 4. 计算重叠区域的物理索引范围（消除内层 if）
        # x的有效范围: [1, L]
        # y的有效范围: [1+k, L+k]
        start_i = max(1, 1 + k)
        end_i   = min(L, L + k)

        s = zero(T)

        # 5. SIMD 累加
        # 编译器会自动优化成向量指令，因为内存访问是连续的
        @simd for i in start_i:end_i
            s += x[i] * conj(y[i-k])
        end

        out[idx] = s
    end
    return out
end

function modes_TM(p::T, f::T, nr::T, ng::T,
    n1::T, n2::T, λ::T, θ::T, O1::Integer, O2::Integer) where {T<:AbstractFloat}

    M = O2-O1+1 #total number of diffraction orders
    k0 = 2*pi/λ
    eps0 = nr^2*f + ng^2*(1-f)
    Eps = [(nr^2-ng^2) * sinc(f*i) * f for i=1:(M-1)]
    ieps0 = 1/nr^2*f + 1/ng^2*(1-f)
    # The modal norm uses the full difference range, independent of the order origin.
    iEps = [ieps0; [(inv(nr^2)-inv(ng^2))*sinc(f*i)*f for i in 1:M-1]]
    P = SymmetricToeplitz(iEps)
    E = SymmetricToeplitz([[eps0];Eps])
    chol = cholesky(E)
    L = chol.L
    U = chol.U
    kx = [n1 * sin(θ) - i * (λ/p) for i=O1:O2]
    kx_2 = kx.^2
    KX = Diagonal(kx)
    Z = L\(KX*L)
    EB = Z' * Z - U * L #EB is Symmetric
    qsqr,w0 = eigen(Symmetric(EB));
    w = L * w0
    q = sqrt.(complex.(-qsqr))
    for i = 1:M
        v = w[:,i]
        s = sqrt(dot(v,P*v))
        w[:,i] ./= s
    end
    return q,w
end
