# Eigensolver callback contract: (A_gpu, k, rows) -> (lowest_values, vectors[rows,:]).
# Defaults to MKL. Experimental GPU solvers can be supplied without changing TM.
function _te_cpu_modes(A, k, rows)
    H = Symmetric(Array(A))
    F = k == size(A,1) ? eigen!(H) : eigen!(H, 1:k)
    return F.values, length(rows) == size(A,1) ? F.vectors : F.vectors[rows,:]
end

function _te_modes(solver, A, k, rows)
    solver === :ipt && return SmallTEEigen.ipt(A,k,rows)
    if solver === :jacobi
        k < size(A,1) && return SmallTEEigen.jacobi(A,k,rows;compact=true)
        # Reuse the scan solver's row tiling for full 81×81 eigenvectors.
        l,V = te_scan_modes(reshape(A,size(A)...,1),(k-1)÷2;backend=:jacobi)
        return vec(l),reshape(V,length(rows),k)
    end
    solver === :cpu && return _te_cpu_modes(A,k,rows)
    solver isa Symbol && throw(ArgumentError("unknown TE eigensolver $solver"))
    return solver(A,k,rows)
end

"""
    fast_rcwa_TE(..., N, Nc; eigensolver=:cpu, modes=nothing, boundary=:auto)

Use `:ipt` for adaptive GPU IPT with checked GPU Jacobi fallback
(`2 ≤ N ≤ 40`, `0 ≤ Nc ≤ min(9,N)`), `:jacobi` for compact GPU Jacobi,
or pass a callable accepting (A, k, rows). Precomputed modes take priority.
Scalar boundary options are :tiled (Nc ≤ 15), :cublas, or :auto.
"""
function fast_rcwa_TE(p::Float32, f::Float32, d::Float32, nr::Float32, ng::Float32,
    n1::Float32, n2::Float32, λ::Float32, θ::Float32, N::Integer, Nc::Integer;
    eigensolver=:cpu, modes=nothing, boundary=:auto)

    N,Nc = Int(N),Int(Nc)
    0 <= Nc <= N || throw(ArgumentError("expected 0 <= Nc <= N"))
    M = 2*Nc+1
    qsqr,w = if isnothing(modes)
        ind0 = N+1
        orders = CuArray(collect(Int32(-N):Int32(N)))
        kx0, step = n1*sin(θ), λ/p
        kx = @. kx0 - orders*step
        kx_2a = kx.^2
        eps0 = nr^2*f + ng^2*(1-f)
        Eps = [(nr^2-ng^2) * sinc(f*i) * f for i=1:(2*N)]
        E = cuda_toeplitz([[eps0];Eps],[[eps0];Eps])
        A = Diagonal(kx_2a) - E
        solver = _select_eigensolver(eigensolver,:TE,N,Nc)
        _te_modes(solver, A, M, (ind0-Nc):(ind0+Nc))
    else
        length(modes[1]) == M && size(modes[2]) == (M,M) ||
            throw(DimensionMismatch("expected $M values and a $M by $M mode matrix"))
        modes
    end
    return _propagate_single(p,d,n1,n2,λ,θ,N,Nc,reshape(qsqr,M,1),
                             reshape(w,M,M,1),nothing,boundary)
end

function te_scan_matrix_kernel!(A,coeff,kx_squared)
    idx = (blockIdx().x-1)*blockDim().x+threadIdx().x
    n = size(A,1)
    if idx <= length(A)
        i = (idx-1)%n+1
        j = ((idx-1)÷n)%n+1
        point = (idx-1)÷(n*n)+1
        @inbounds A[idx] = (i==j ? kx_squared[i,point] : 0f0)-coeff[abs(i-j)+1]
    end
    return
end

"Assemble TE matrices for paired wavelength/angle points; other parameters are fixed."
function te_scan_matrices(p::Float32,f::Float32,nr::Float32,ng::Float32,n1::Float32,
                          wavelengths::Vector{Float32},angles::Vector{Float32},N::Integer)
    length(wavelengths) == length(angles) > 0 || throw(DimensionMismatch("scan vectors must have equal positive length"))
    N >= 0 || throw(ArgumentError("N must be nonnegative"))
    coeff = CuArray([nr^2*f+ng^2*(1-f);[(nr^2-ng^2)*sinc(f*i)*f for i in 1:2N]])
    A = CuArray{Float32}(undef,2N+1,2N+1,length(wavelengths))
    # Match single-point Float32 rounding: sin and wavelength/p on the CPU,
    # fused kx broadcast, then a separately rounded square before subtracting E.
    # Fusing the square/subtraction changes the CPU eigensolver near cutoffs.
    kx0 = CuArray(reshape(n1.*sin.(angles),1,:))
    steps = CuArray(reshape(wavelengths./p,1,:))
    orders = CuArray(collect(Int32(-N):Int32(N)))
    kx = @. kx0-orders*steps
    kx_squared = kx.^2
    @cuda threads=256 blocks=cld(length(A),256) te_scan_matrix_kernel!(A,coeff,kx_squared)
    return A
end

"Checked, allocating eigen-stage for a GPU-resident TE batch. CPU BLAS settings belong to the caller."
function te_scan_modes(A::CuArray{Float32,3},Nc::Integer;backend=:cpu,workers=1,restart_interval=16)
    n,_,batch = size(A)
    isodd(n) && 0 <= Nc <= (n-1)÷2 || throw(ArgumentError("invalid truncation"))
    backend = _select_eigensolver(backend,:TE,(n-1)÷2,Nc)
    k,center = 2Nc+1,(n+1)÷2
    rows = (center-Nc):(center+Nc)
    if backend == :cpu
        l,V = CPUScan.cpu_scan(Array(A),k,rows;workers=workers)
        return CuArray(l),CuArray(V)
    elseif backend == :jacobi
        if n <= 81 && 4*(n*n+n*k+5*(n+1)) > 48*1024
            return SmallTEEigen.jacobi_transformed_batch(A,k,rows,CuArray(Matrix{Float32}(I,n,n)))
        end
        return SmallTEEigen.jacobi_batch(A,k,rows)
    elseif backend == :ipt
        return SmallTEEigen.ipt_batch(A,k,rows)
    elseif backend in (:davidson_cold,:davidson_warm)
        isdefined(@__MODULE__, :PartialTEEigen) ||
            throw(ArgumentError("load experimental/partial_eigen.jl for Davidson scans"))
        ws = PartialTEEigen.DavidsonScanWorkspace(n,k,batch)
        PartialTEEigen.davidson_scan!(ws,A;warm=backend==:davidson_warm,restart_interval=restart_interval)
        PartialTEEigen.check_davidson_scan(ws)
        return ws.values,ws.vectors[rows,:,:]
    end
    throw(ArgumentError("unknown scan backend $backend"))
end

"Complete TE scan with batched assembly, mode selection, boundary solve and propagation."
function fast_rcwa_TE_scan(p::Float32,f::Float32,d::Float32,nr::Float32,ng::Float32,
                           n1::Float32,n2::Float32,wavelengths::Vector{Float32},
                           angles::Vector{Float32},N::Integer,Nc::Integer;
                           backend=:cpu,workers=1,restart_interval=16,modes=nothing)
    0 <= Nc <= N || throw(ArgumentError("expected 0 <= Nc <= N"))
    l,V = if isnothing(modes)
        A = te_scan_matrices(p,f,nr,ng,n1,wavelengths,angles,N)
        te_scan_modes(A,Nc;backend,workers,restart_interval)
    else
        modes
    end
    return propagate_te_scan(p,f,d,nr,ng,n1,n2,wavelengths,angles,N,Nc,l,V)
end

"""
    fast_rcwa_TE(..., wavelengths, angles, N, Nc; eigensolver=:cpu, workers=1, modes=nothing)

Solve paired Float32 wavelength/angle vectors. Return two GPU matrices with
diffraction orders in rows and scan points in columns. The default uses MKL for
the eigenpairs. Set `eigensolver=:ipt` or `:jacobi` for GPU eigenpairs.
"""
function fast_rcwa_TE(p::Float32,f::Float32,d::Float32,nr::Float32,ng::Float32,
                      n1::Float32,n2::Float32,wavelengths::Vector{Float32},
                      angles::Vector{Float32},N::Integer,Nc::Integer;
                      eigensolver=:cpu,workers=1,restart_interval=16,modes=nothing)
    fast_rcwa_TE_scan(p,f,d,nr,ng,n1,n2,wavelengths,angles,N,Nc;
                      backend=eigensolver,workers,restart_interval,modes)
end
