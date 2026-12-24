function _te_point_modes(A,k,::Val{:ipt})
    vals,V,_ = _ipt_te_modes(A isa Matrix ? A : Matrix(A),k)
    return vals,V
end

# Adaptive, diagonally preconditioned iteration for the lowest TE modes.
# The central block is rotated before iteration. The remaining couplings
# stay in the operator. Every accepted result is checked in the input basis.
function _ipt_te_modes(A::Matrix{T}, k::Integer; maxiter=24) where {T<:Union{Float32,Float64}}
    n,m = size(A)
    n == m && 1 <= k <= n || throw(ArgumentError("invalid eigensystem dimensions"))
    all(isfinite,A) || throw(ArgumentError("nonfinite TE matrix"))
    maxiter >= 0 || throw(ArgumentError("invalid iteration limit"))
    requested = k
    fallback() = begin
        F = requested == n ? eigen(Symmetric(A)) : eigen(Symmetric(A),1:requested)
        (F.values,F.vectors,false)
    end
    # Full spectrum and small matrices are handled efficiently by LAPACK.
    (k == n || n < 9 || maxiter == 0) && return fallback()
    # Include a few neighbours so the certificate for small k is not
    # dominated by the first unselected, strongly coupled Fourier orders.
    k = max(5,k)
    # At first-order Littrow incidence the low modes occur in pairs
    # about the half-order. Include both members in the rotated block.
    mid = n÷2+1
    tied(j) = abs(A[mid,mid]-A[j,j]) <= 8eps(T)*max(one(T),abs(A[mid,mid]))
    shift = tied(mid+1) ? 1 : tied(mid-1) ? -1 : 0
    if shift != 0 && isodd(k)
        k += 1
        k >= n && return fallback()
    end
    block = min(n,max(9,k+4))
    lo = (n-block)÷2+1 + (shift > 0 && iseven(block) && block < n)
    ix = lo:lo+block-1
    F = eigen!(Symmetric(A[ix,ix]))
    Q = F.vectors
    B = copy(A)
    tmp = view(A,:,ix)*Q
    B[:,ix] .= tmp
    B[ix,:] .= tmp'
    B[ix,ix] .= Diagonal(F.values)
    d = diag(B)
    anchors = sortperm(d)
    for j in 1:k
        a,b = d[anchors[j]],d[anchors[j+1]]
        b-a > 8eps(T)*max(one(T),abs(a),abs(b)) || return fallback()
    end
    # Interlacing bounds λ[k+1] below by the smallest eigenvalue of
    # the complementary principal block. Estimate it by Gershgorin.
    rest = view(anchors,k+1:n)
    edge = T(Inf)
    @inbounds for j in rest
        radius = zero(T)
        for i in rest
            i != j && (radius += abs(B[i,j]))
        end
        edge = min(edge,d[j]-radius)
    end
    @inbounds for i in 1:n
        B[i,i] = zero(T)
    end
    X = zeros(T,n,k)
    for a in 1:k
        X[anchors[a],a] = one(T)
    end
    Z = similar(X)
    tol = T === Float64 ? T(1e-10) : T(8e-5)
    for iter in 1:maxiter
        mul!(Z,B,X)
        residual2 = zero(T)
        @inbounds for a in 1:k
            h = anchors[a]
            mu = d[h]+Z[h,a]
            # Each column has X[h,a] = 1. A near-zero denominator outside
            # the anchor invalidates the step and forces an MKL solve.
            err2 = zero(T)
            smallest = T(Inf)
            @simd for i in 1:n
                den = mu-d[i]
                err2 += abs2(Z[i,a]-den*X[i,a])
                divisor = ifelse(i == h,one(T),den)
                smallest = min(smallest,abs(divisor))
                X[i,a] = Z[i,a]/divisor
            end
            smallest > eps(T)*max(one(T),abs(mu)) || return fallback()
            X[h,a] = one(T)
            residual2 = max(residual2,err2)
        end
        isfinite(residual2) || return fallback()
        residual2 <= tol^2 || continue

        # Only pay for final certification once. Restore the original basis
        # and use Rayleigh quotients and residuals from the unmodified A.
        X[ix,:] .= Q*X[ix,:]
        for col in eachcol(X)
            normalize!(col)
        end
        mul!(Z,A,X)
        vals = Vector{T}(undef,k)
        previous = T(-Inf)
        @inbounds for a in 1:k
            u,z = view(X,:,a),view(Z,:,a)
            v = dot(u,z)
            vals[a] = v
            z .-= v .* u
            err = norm(z)
            err <= tol && previous < v-err || return fallback()
            previous = v+err
        end
        previous < edge && norm(X'*X-I) <= 10tol || return fallback()
        return requested == k ? (vals,X,true) : (vals[1:requested],X[:,1:requested],true)
    end
    fallback()
end
