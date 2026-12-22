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

function modes_TM(p::T, f::T, nr::T, ng::T,
    n1::T, n2::T, λ::T, θ::T, O1::Integer, O2::Integer) where {T<:AbstractFloat}

    O1 <= O2 || throw(ArgumentError("expected O1 <= O2"))
    M = O2-O1+1 #total number of diffraction orders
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
