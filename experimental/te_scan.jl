# Loaded by rcwa_CUDA.jl. Only the optional Davidson backends need partial_eigen.jl.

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

_te_device_array(a::CuArray) = a
_te_device_array(a) = CuArray(a)

"""
    propagate_te_scan(p,f,d,nr,ng,n1,n2,wavelengths,angles,N,Nc,values,vectors)

Propagate precomputed modes for paired points. Both modal arrays are read-only.
With k=2Nc+1, each point owns one complex 2k×2k system with a single RHS.
"""
function propagate_te_scan(p,f,d,nr,ng,n1,n2,wavelengths,angles,N,Nc,values,vectors)
    _propagate_scan(p,d,n1,n2,wavelengths,angles,N,Nc,values,vectors,nothing)
end

# TE uses W itself in V=W*Q. TM supplies its second modal matrix EW so that
# V=EW*Q, and uses the magnetic-field admittance and incident normalization.
function _propagate_scan(p,d,n1,n2,wavelengths,angles,N,Nc,values,vectors,ew)
    0 <= Nc <= N || throw(ArgumentError("expected 0 <= Nc <= N"))
    batch = length(wavelengths)
    length(angles) == batch > 0 ||
        throw(DimensionMismatch("scan vectors must have equal positive length"))
    k = 2Int(Nc)+1
    size(values) == (k,batch) && size(vectors) == (k,k,batch) ||
        throw(DimensionMismatch("expected modes of size ($k,$batch) and ($k,$k,$batch)"))
    waves, theta = _te_device_array(wavelengths), _te_device_array(angles)
    l, W = _te_device_array(values), _te_device_array(vectors)
    tm = !isnothing(ew)
    EW = tm ? _te_device_array(ew) : W
    size(EW) == size(W) || throw(DimensionMismatch("TM field matrices must have the same size"))
    return _cuda_propagate(p,d,n1,n2,waves,theta,k,batch,l,W,EW,tm,nothing)
end

function _cuda_propagate(p,d,n1,n2,waves,theta,k,batch,l,W,EW,tm,offset)
    q = CuMatrix{ComplexF32}(undef,k,batch)
    x, y1, y2 = similar(q), similar(q), similar(q)
    nc = CuVector{Float32}(undef,batch)
    AA = CuArray{ComplexF32}(undef,2k,2k,batch)
    rhs = CuArray{ComplexF32}(undef,2k,1,batch)
    DR = CuMatrix{Float32}(undef,k,batch)
    DT = similar(DR)

    threads = 128
    blocks = cld(k*batch,threads)
    @cuda threads=threads blocks=blocks te_factors_kernel!(
        q,x,y1,y2,nc,l,waves,theta,p,d,n1,n2,Val(tm),offset)
    @cuda threads=threads blocks=cld(k*k*batch,threads) te_boundary_kernel!(
        AA,rhs,W,EW,q,x,y1,y2,nc,offset)

    # One pivoted factorization per system. Use a dedicated single-RHS kernel
    # for the solves (cuBLAS getrsBatched faults on some larger Windows cases).
    pivots,info,_ = CUDA.CUBLAS.getrf_strided_batched!(AA,true)
    shared = 2k*sizeof(ComplexF32) <= 32*1024
    bytes = shared ? 2k*sizeof(ComplexF32) : 0
    solve_threads = min(128,32*cld(2k,32))
    @cuda threads=solve_threads blocks=batch shmem=bytes te_lu_solve_kernel!(
        AA,rhs,pivots,info,Val(shared))
    @cuda threads=threads blocks=blocks te_efficiencies_kernel!(
        DR,DT,W,rhs,x,y1,y2,nc,info,offset)

    # One small transfer for the entire batch, with no per-point scalar reads.
    pol = tm ? "TM" : "TE"
    for (index,code) in pairs(Array(info))
        point = index + something(offset,0)
        code > 0 && error("singular $pol boundary matrix at point $point (pivot $code)")
        code == -2 && error("invalid $pol pivot at point $point")
        code < 0 && error("nonfinite $pol propagation at point $point (info=$code)")
    end
    return DR,DT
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

function _grid_store!(R,T,r,t,rows,offset)
    z = (blockIdx().x-1)*blockDim().x+threadIdx().x
    b = size(r,2)
    if z <= b*length(rows)
        j,o = (z-1)%b+1,(z-1)÷b+1
        @inbounds begin
            R[offset+j,o] = r[rows[o],j]
            T[offset+j,o] = t[rows[o],j]
        end
    end
    return
end

function _grid_propagate(periods,depths,n1,n2,wave,angles,N,Nc,values,W,ew,orders,batch_size)
    np,nd,k = length(periods),length(depths),2Nc+1
    R = CuMatrix{Float32}(undef,np*nd,length(orders))
    T = similar(R)
    ps,ds,theta = CuArray(periods),CuArray(depths),CuArray(angles)
    rows = CuArray(Int32.(orders .+ Nc .+ 1))
    for offset in 0:batch_size:np*nd-1
        count = min(batch_size,np*nd-offset)
        r,t = _cuda_propagate(ps,ds,n1,n2,wave,theta,k,count,values,W,
                              something(ew,W),!isnothing(ew),offset)
        @cuda threads=128 blocks=cld(count*length(orders),128) _grid_store!(
            R,T,r,t,rows,offset)
    end
    return reshape(R,np,nd,:),reshape(T,np,nd,:)
end
