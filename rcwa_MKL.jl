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

"Full-order TM diffraction. The default uses Li's inverse rule."
function rcwa_TM(p::T, f::T, d::T, nr::T, ng::T,
                 n1::T, n2::T, λ::T, θ::T, N::Integer;
                 factorization=:li) where {T<:AbstractFloat}
    fast_rcwa_TM(p,f,d,nr,ng,n1,n2,λ,θ,N,N;factorization)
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

# E and P are finite Fourier convolutions of ε and 1/ε, respectively.
function _mkl_convolution(a,b,f,n)
    coeff = [a*f+b*(1-f); [(a-b)*sinc(f*i)*f for i in 1:n-1]]
    [coeff[abs(i-j)+1] for i in 1:n, j in 1:n]
end

# Return the lowest length(rows) modes of the FULL operator. Transform the
# entire eigenvector before selecting physical Fourier rows, as in CUDA.
function _mkl_tm_modes(p,f,nr,ng,n1,λ,θ,orders,rows,factorization)
    factorization in (:li,:strict,:direct_p) ||
        throw(ArgumentError("unknown TM factorization $factorization"))
    all(x -> isfinite(x) && x > 0, (p,nr,ng,n1,λ)) && 0 <= f <= 1 && isfinite(θ) ||
        throw(ArgumentError("expected positive indices, wavelength and period, and 0 <= f <= 1"))
    n,k = length(orders),length(rows)
    E = _mkl_convolution(nr^2,ng^2,f,n)
    P = factorization == :strict && k < n ? nothing :
        _mkl_convolution(inv(nr^2),inv(ng^2),f,n)
    K = Diagonal(n1*sin(θ) .- orders .* (λ/p))
    L = cholesky!(Symmetric(E,:L)).L
    if factorization == :li
        # P=R*R', H=R⁻¹(K E⁻¹ K-I)R⁻ᵀ. Use triangular solves throughout.
        R = cholesky(Symmetric(P)).L
        Z = L \ Matrix(K)
        H = (R \ (Z'*Z-I)) / R'
    elseif factorization == :strict
        Z = L \ (K*Matrix(L))
        H = Z'*Z - L'*L
    else
        H = L'*(K*P*K-I)*L
    end
    F = k == n ? eigen!(Symmetric(H)) : eigen!(Symmetric(H),1:k)
    W = if factorization == :li
        (R' \ F.vectors)[rows,:]
    else
        # Only materialize the requested rows of L*U, retaining all n columns of L.
        L[rows,:]*F.vectors
    end
    return F.values,W,L,P,K.diag[rows]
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
    vals,W,L,P,kx = _mkl_tm_modes(p,f,nr,ng,n1,λ,θ,-N:N,rows,factorization)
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

"TM propagation constants and physical Fourier modes, normalized to v′Pv=1."
function modes_TM(p::T, f::T, nr::T, ng::T,
                  n1::T, n2::T, λ::T, θ::T, O1::Integer, O2::Integer;
                  factorization=:li) where {T<:AbstractFloat}
    O1 <= O2 || throw(ArgumentError("expected O1 <= O2"))
    orders = Int(O1):Int(O2)
    vals,W,_,P,_ = _mkl_tm_modes(p,f,nr,ng,n1,λ,θ,orders,1:length(orders),factorization)
    for v in eachcol(W)
        v ./= sqrt(dot(v,P*v))
    end
    return sqrt.(complex.(-vals)),W
end
