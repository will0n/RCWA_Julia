# Real, lossless 1D TM problem. Only the modal field relation and exterior
# admittances differ from TE after the eigenvectors are in the Fourier basis.
function _tm_convolution(a,b,f,n)
    c = [a*f + b*(1-f); [(a-b)*sinc(f*j)*f for j in 1:n-1]]
    [c[abs(i-j)+1] for i in 1:n, j in 1:n]
end

# K = aI-bM varies across the scan. Factor the geometry only once and
# expand H = (a Z0-b Z1)'(a Z0-b Z1) - S'S as a quadratic in a and b.
# Assembly at every new point then costs O(n²). Use Float64 for this setup
# to avoid magnifying coefficient cancellation near low eigenvalues.
function _tm_geometry(f,nr,ng,N,k,factorization)
    n = 2N+1
    frac = Float64(f)
    er,eg = Float64(nr)^2,Float64(ng)^2
    E = _tm_convolution(er,eg,frac,n)
    L = cholesky(Symmetric(E)).L
    M = Diagonal(Float64.(-N:N))
    P = factorization == :strict ? nothing : _tm_convolution(inv(er),inv(eg),frac,n)
    if factorization == :li
        # Li (1996), equations (3)-(4): P⁻¹(K E⁻¹ K - I).
        # P = R R', S = R⁻ᵀ, hence S S' = P⁻¹. No explicit inverse of P.
        S = cholesky(Symmetric(P)).U \ Matrix{Float64}(I,n,n)
        Z0, Z1 = L \ S, L \ (M*S)
        field = P[1:k,1:k]
    else
        S = Matrix(L)
        # Leading Cholesky block factors the cropped E exactly by Toeplitz
        # translation invariance. It is used only AFTER the full S*U rotation.
        field = S[1:k,1:k]
        if factorization == :strict
            # E(K E⁻¹ K - I). Equivalent to Z'Z-L'L with Z=L\(K*L).
            Z0, Z1 = Matrix{Float64}(I,n,n), L \ (M*S)
        else
            # Direct Fourier products E(K P K - I), a separate comparison.
            U = cholesky(Symmetric(P)).U
            Z0, Z1 = U*S, U*(M*S)
        end
    end
    cross = Z0'*Z1
    c0 = factorization == :strict ? Z0 : Z0'*Z0
    coeff = cat(c0, cross+cross', Z1'*Z1, S'*S; dims=3)
    return (;S,field,coeff)
end

@inline function _tm_entry(c,i,j,aa,ab,bb)
    # Read the same triangle for each pair, even with different BLAS rounding.
    u,v = minmax(i,j)
    @inbounds return (aa*c[u,v,1] - ab*c[u,v,2]) + (bb*c[u,v,3] - c[u,v,4])
end

function _tm_assemble_kernel!(H,c,params)
    z = (blockIdx().x-1)*blockDim().x + threadIdx().x
    if z <= length(H)
        n = size(H,1)
        i,j,b = (z-1)%n+1, ((z-1)÷n)%n+1, (z-1)÷(n*n)+1
        @inbounds a,step = params[1,b],params[2,b]
        @inbounds H[z] = Float32(_tm_entry(c,i,j,a*a,a*step,step*step))
    end
    return
end

function _tm_mkl_chunk!(vals,W,coeff,Srows,params,points)
    n,k = size(coeff,1),size(vals,1)
    H = Matrix{Float64}(undef,n,n)
    cropped = Matrix{Float64}(undef,k,k)
    for b in points
        a,step = params[1,b],params[2,b]
        @inbounds for j in 1:n, i in 1:j
            H[i,j] = _tm_entry(coeff,i,j,a*a,a*step,step*step)
        end
        # Only the upper triangle of the scratch buffer is populated.
        F = eigen!(Symmetric(H,:U),1:k)
        mul!(cropped,Srows,F.vectors)
        copyto!(view(vals,:,b),F.values)
        copyto!(view(W,:,:,b),cropped)
    end
    return nothing
end

function _tm_mkl_modes(geom,params,rows,workers)
    k,batch = length(rows),size(params,2)
    vals = Matrix{Float32}(undef,k,batch)
    W = Array{Float32}(undef,k,k,batch)
    Srows = geom.S[rows,:]
    tasks = min(batch,workers)
    if tasks == 1
        _tm_mkl_chunk!(vals,W,geom.coeff,Srows,params,1:batch)
    else
        @sync for t in 1:tasks
            points = (fld((t-1)*batch,tasks)+1):fld(t*batch,tasks)
            Threads.@spawn _tm_mkl_chunk!(vals,W,geom.coeff,Srows,params,points)
        end
    end
    return CuArray(vals),CuArray(W)
end

"""
    tm_scan_modes(p,f,nr,ng,n1,waves,angles,N,Nc; backend=:cpu, factorization=:li, workers=1)

Return GPU arrays (q², W, EW) for paired points, with W in the physical
Fourier basis. The third array gives V = EW * diag(q). Select :li for
Li's inverse rule, :strict for the previous CUDA operator, or :direct_p
to compare the direct reciprocal-permittivity product.
"""
function tm_scan_modes(p,f,nr,ng,n1,waves,angles,N::Integer,Nc::Integer;
                       backend=:cpu,factorization=:li,workers=1)
    batch = length(waves)
    length(angles) == batch > 0 || throw(DimensionMismatch("expected equally many wavelengths and angles"))
    0 <= Nc <= N || throw(ArgumentError("expected 0 <= Nc <= N"))
    factorization in (:strict,:li,:direct_p) || throw(ArgumentError("unknown TM factorization $factorization"))
    backend in (:cpu,:jacobi) || throw(ArgumentError("unknown TM eigensolver $backend"))
    backend == :jacobi && N > 40 && throw(ArgumentError("GPU Jacobi requires N <= 40"))
    workers isa Integer && 1 <= workers <= Threads.nthreads() ||
        throw(ArgumentError("workers must be between 1 and Threads.nthreads()"))
    all(x -> isfinite(x) && x > 0, (p,nr,ng,n1)) && 0 <= f <= 1 ||
        throw(ArgumentError("TM requires positive period and real indices, with 0 <= f <= 1"))
    all(x -> isfinite(x) && x > 0,waves) && all(isfinite,angles) ||
        throw(ArgumentError("invalid TM wavelength or angle"))
    N,Nc = Int(N),Int(Nc)
    n,k = 2N+1,2Nc+1
    rows = (N+1-Nc):(N+1+Nc)
    geom = _tm_geometry(f,nr,ng,N,k,factorization)
    params = Matrix{Float64}(undef,2,batch)
    for b in 1:batch
        params[1,b] = n1*sin(Float64(angles[b]))
        params[2,b] = Float64(waves[b])/p
    end
    vals,W = if backend == :cpu
        _tm_mkl_modes(geom,params,rows,Int(workers))
    else
        H = CuArray{Float32}(undef,n,n,batch)
        coeff,ab = CuArray(geom.coeff),CuArray(params)
        @cuda threads=256 blocks=cld(length(H),256) _tm_assemble_kernel!(H,coeff,ab)
        SmallTEEigen.jacobi_transformed_batch(H,k,rows,CuArray(Float32.(geom.S)))
    end

    # Apply one common material operator to all k*batch columns at once.
    field = CuArray(Float32.(geom.field))
    Wflat = reshape(W,k,:)
    if factorization == :li
        EW = field*Wflat
    else
        EW = copy(Wflat)
        CUDA.CUBLAS.trsm!('L','L','N','N',1f0,field,EW)
        CUDA.CUBLAS.trsm!('L','L','T','N',1f0,field,EW)
    end
    return vals,W,reshape(EW,k,k,batch)
end

function fast_rcwa_TM_scan(p::Float32,f::Float32,d::Float32,nr::Float32,ng::Float32,
                           n1::Float32,n2::Float32,waves::Vector{Float32},
                           angles::Vector{Float32},N::Integer,Nc::Integer;
                           backend=:cpu,factorization=:li,workers=1)
    isfinite(n2) && n2 > 0 || throw(ArgumentError("expected positive output index"))
    vals,W,EW = tm_scan_modes(p,f,nr,ng,n1,waves,angles,N,Nc;backend,factorization,workers)
    return _propagate_scan(p,d,n1,n2,waves,angles,N,Nc,vals,W,EW)
end

"""
    fast_rcwa_TM(p,f,d,nr,ng,n1,n2,waves,angles,N,Nc;
                 eigensolver=:cpu, factorization=:li, workers=1)

Use MKL (:cpu) or GPU Jacobi (:jacobi, N ≤ 40) with batched GPU propagation.
Scalar inputs return vectors. Paired Float32 vectors return matrices whose
columns are the scan points. See tm_scan_modes for the three discretizations.
"""
function fast_rcwa_TM(p::Float32,f::Float32,d::Float32,nr::Float32,ng::Float32,
                      n1::Float32,n2::Float32,waves::Vector{Float32},
                      angles::Vector{Float32},N::Integer,Nc::Integer;
                      eigensolver=:cpu,factorization=:li,workers=1)
    fast_rcwa_TM_scan(p,f,d,nr,ng,n1,n2,waves,angles,N,Nc;
                      backend=eigensolver,factorization,workers)
end

function fast_rcwa_TM(p::Float32,f::Float32,d::Float32,nr::Float32,ng::Float32,
                      n1::Float32,n2::Float32,wave::Float32,angle::Float32,
                      N::Integer,Nc::Integer;kwargs...)
    r,t = fast_rcwa_TM(p,f,d,nr,ng,n1,n2,[wave],[angle],N,Nc;kwargs...)
    return vec(r),vec(t)
end
