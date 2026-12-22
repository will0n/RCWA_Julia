# Keep the original matrix for a small Rayleigh–Ritz correction. LAPACK
# overwrites the upper triangle, so each worker needs one scratch copy.
function _refinement(n,k)
    m = min(k,7)
    (;H=Matrix{Float32}(undef,n,n), residual=Matrix{Float32}(undef,n,m),
      projected=Matrix{Float32}(undef,m,m))
end

_appl_modes!(H,k,::Nothing) = eigen!(Symmetric(H,:U),1:k)

function _appl_modes!(H,k,work)
    n = size(H,1)
    copyto!(work.H,H)
    # On Accelerate the full divide-and-conquer solve wins for small
    # matrices or a large retained fraction. Avoid full solves for large N.
    vals,U = if n <= 96 && (n <= 20 || 5k >= n)
        LAPACK.syevd!('V','U',work.H)
    else
        F = eigen!(Symmetric(work.H,:U),1:k)
        F.values,F.vectors
    end
    R,B = work.residual,work.projected
    m = size(B,1)
    V = view(U,:,1:m)
    mul!(R,Symmetric(H,:U),V)
    @inbounds for j in 1:m
        @simd for i in 1:n
            R[i,j] -= vals[j]*V[i,j]
        end
    end
    # B = Λ + V' (H V - V Λ). Symmetrize the small correction to avoid
    # choosing a direction in a nearly degenerate pair. Rotate before cropping.
    mul!(B,transpose(V),R)
    @inbounds for j in 1:m
        B[j,j] += vals[j]
        for i in 1:j-1
            B[i,j] = (B[i,j]+B[j,i])*0.5f0
        end
    end
    λ,Z = LAPACK.syev!('V','U',B)
    mul!(R,V,Z)
    copyto!(V,R)
    copyto!(vals,1,λ,1,m)
    return (;values=view(vals,1:k),vectors=view(U,:,1:k))
end

# Specialize only the Apple module's scalar diffraction routines.
function _cpu_diffraction_modes(H::AbstractMatrix{Float32},k=size(H,1))
    F = _appl_modes!(Matrix(H),k,_refinement(size(H,1),k))
    return F.values,F.vectors
end
