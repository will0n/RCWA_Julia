function modes_TE(p::T, f::T, nr::T, ng::T,
    n1::T, n2::T, λ::T, θ::T, O1::Integer, O2::Integer) where {T<:AbstractFloat}

    O1 <= O2 || throw(ArgumentError("expected O1 <= O2"))
    M = O2-O1+1 #total number of diffraction orders
    eps0 = nr^2*f + ng^2*(1-f)
    Eps = [(nr^2-ng^2) * sinc(f*i) * f for i=1:(M-1)]
    E = SymmetricToeplitz([[eps0];Eps])
    kx = [n1 * sin(θ) - i * (λ/p) for i=O1:O2]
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

# Return the lowest length(rows) modes of the FULL operator. Transform the
# entire eigenvector before selecting physical Fourier rows, as in CUDA.
function _cpu_tm_modes(p,f,nr,ng,n1,λ,θ,orders,rows,factorization)
    factorization in (:li,:strict,:direct_p) ||
        throw(ArgumentError("unknown TM factorization $factorization"))
    all(x -> isfinite(x) && x > 0, (p,nr,ng,n1,λ)) && 0 <= f <= 1 && isfinite(θ) ||
        throw(ArgumentError("expected positive indices, wavelength and period, and 0 <= f <= 1"))
    n,k = length(orders),length(rows)
    E = _tm_convolution(nr^2,ng^2,f,n)
    P = factorization == :strict && k < n ? nothing :
        _tm_convolution(inv(nr^2),inv(ng^2),f,n)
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

"TM propagation constants and physical Fourier modes, normalized to v′Pv=1."
function modes_TM(p::T, f::T, nr::T, ng::T,
                  n1::T, n2::T, λ::T, θ::T, O1::Integer, O2::Integer;
                  factorization=_TM_MODE_DEFAULT) where {T<:AbstractFloat}
    O1 <= O2 || throw(ArgumentError("expected O1 <= O2"))
    orders = Int(O1):Int(O2)
    vals,W,_,P,_ = _cpu_tm_modes(p,f,nr,ng,n1,λ,θ,orders,1:length(orders),factorization)
    for v in eachcol(W)
        v ./= sqrt(dot(v,P*v))
    end
    return sqrt.(complex.(-vals)),W
end
