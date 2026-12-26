function _check_mode_inputs(p,f,nr,ng,n1,n2,w,theta)
    all(isfinite,(p,f,nr,ng,n1,n2,w,theta)) && min(p,nr,ng,n1,w)>0 && 0<=f<=1 ||
        throw(ArgumentError("expected finite inputs, positive period, wavelength and material indices, and 0 ≤ f ≤ 1"))
end

function _mode_count(O1,O2,nmodes)
    O1 <= O2 || throw(ArgumentError("expected O1 <= O2"))
    n = Int(O2-O1+1)
    nmodes isa Integer && 1 <= nmodes <= n ||
        throw(ArgumentError("nmodes must lie in 1:$n"))
    return n,Int(nmodes)
end

function modes_TE(p::T, f::T, nr::T, ng::T,
    n1::T, n2::T, λ::T, θ::T, O1::Integer, O2::Integer;
    nmodes=O2-O1+1, eigensolver=:cpu) where {T<:AbstractFloat}

    _check_mode_inputs(p,f,nr,ng,n1,n2,λ,θ)
    M,k = _mode_count(O1,O2,nmodes)
    H = _te_mode_operator(p,f,nr,ng,n1,λ,θ,Int(O1):Int(O2))
    solver = eigensolver === :auto ? :cpu : eigensolver
    if solver === :cpu
        F = k == M ? eigen!(Symmetric(H)) : eigen!(Symmetric(H),1:k)
        vals,w = F.values,F.vectors
    elseif solver === :ipt && isdefined(@__MODULE__, :_ipt_te_modes) &&
           T <: Union{Float32,Float64}
        vals,w,_ = _ipt_te_modes(H,k)
    else
        throw(ArgumentError("unsupported TE eigensolver $eigensolver"))
    end
    return sqrt.(complex.(-vals)),w
end

function _te_mode_operator(p,f,nr,ng,n1,λ,θ,orders)
    H = _tm_convolution(-nr^2,-ng^2,f,length(orders))
    a,b = n1*sin(θ),λ/p
    for (j,i) in enumerate(orders)
        H[j,j] += (a-i*b)^2
    end
    H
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

# Construct the full symmetric TM operator and its physical transformations.
function _tm_mode_operator(p,f,nr,ng,n1,λ,θ,orders,factorization; need_P=true)
    factorization in (:li,:strict,:direct_p) ||
        throw(ArgumentError("unknown TM factorization $factorization"))
    all(x -> isfinite(x) && x > 0, (p,nr,ng,n1,λ)) && 0 <= f <= 1 && isfinite(θ) ||
        throw(ArgumentError("expected positive indices, wavelength and period, and 0 <= f <= 1"))
    n = length(orders)
    E = _tm_convolution(nr^2,ng^2,f,n)
    P = need_P ? _tm_convolution(inv(nr^2),inv(ng^2),f,n) : nothing
    K = Diagonal(n1*sin(θ) .- orders .* (λ/p))
    L = cholesky!(Symmetric(E,:L)).L
    R = nothing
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
    return H,L,P,K,R
end

# Restore physical Fourier rows after solving the full operator.
function _cpu_tm_modes(p,f,nr,ng,n1,λ,θ,orders,rows,factorization; nmodes=length(rows))
    n,k = length(orders),nmodes
    H,L,P,K,R = _tm_mode_operator(p,f,nr,ng,n1,λ,θ,orders,factorization;
                                  need_P=factorization != :strict || length(rows)==n)
    F = k == n ? eigen!(Symmetric(H)) : eigen!(Symmetric(H),1:k)
    W = if factorization == :li
        U = ldiv!(R',F.vectors)
        length(rows)==n ? U : U[rows,:]
    elseif length(rows)==n
        L*F.vectors
    else
        # Only materialize the requested rows of L*U, retaining all n columns of L.
        L[rows,:]*F.vectors
    end
    return F.values,W,L,P,K.diag[rows]
end

"TM propagation constants and physical Fourier modes, normalized to v′Pv=1."
function modes_TM(p::T, f::T, nr::T, ng::T,
                  n1::T, n2::T, λ::T, θ::T, O1::Integer, O2::Integer;
                  factorization=_TM_MODE_DEFAULT, nmodes=O2-O1+1,
                  eigensolver=:cpu) where {T<:AbstractFloat}
    _check_mode_inputs(p,f,nr,ng,n1,n2,λ,θ)
    n,k = _mode_count(O1,O2,nmodes)
    eigensolver in (:cpu,:auto) || throw(ArgumentError("unsupported TM eigensolver $eigensolver"))
    orders = Int(O1):Int(O2)
    vals,W,_,P,_ = _cpu_tm_modes(p,f,nr,ng,n1,λ,θ,orders,1:n,factorization;nmodes=k)
    _normalized_tm_modes(vals,W,P,factorization)
end

function _normalized_tm_modes(vals,W,P,factorization)
    k = length(vals)
    # For Li, W=R⁻ᵀU and P=RRᵀ, so W'PW=U'U=I already.
    factorization === :li && return sqrt.(complex.(-vals)),W
    PW = P*W
    for j in 1:k
        scale = sqrt(dot(view(W,:,j),view(PW,:,j)))
        view(W,:,j) ./= scale
    end
    return sqrt.(complex.(-vals)),W
end
