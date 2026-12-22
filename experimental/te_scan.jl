# Load after rcwa_CUDA.jl, small_eigen.jl, partial_eigen.jl and cpu_scan.jl.
# Explicit scan interface; existing single-point solver defaults are unchanged.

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
        return SmallTEEigen.jacobi_batch(A,k,rows)
    elseif backend == :ipt
        return SmallTEEigen.ipt_batch(A,k,rows)
    elseif backend in (:davidson_cold,:davidson_warm)
        ws = PartialTEEigen.DavidsonScanWorkspace(n,k,batch)
        PartialTEEigen.davidson_scan!(ws,A;warm=backend==:davidson_warm,restart_interval=restart_interval)
        PartialTEEigen.check_davidson_scan(ws)
        return ws.values,ws.vectors[rows,:,:]
    end
    throw(ArgumentError("unknown scan backend $backend"))
end

function propagate_te_scan(p,f,d,nr,ng,n1,n2,wavelengths,angles,N,Nc,values,vectors)
    batch = length(wavelengths)
    DR,DT = CUDA.zeros(Float32,2Nc+1,batch),CUDA.zeros(Float32,2Nc+1,batch)
    for point in 1:batch
        modes = (view(values,:,point),view(vectors,:,:,point))
        r,t = fast_rcwa_TE(p,f,d,nr,ng,n1,n2,wavelengths[point],angles[point],Int32(N),Int32(Nc);modes=modes)
        copyto!(view(DR,:,point),r)
        copyto!(view(DT,:,point),t)
    end
    return DR,DT
end

"Complete TE scan: GPU assembly, checked batch eigenpairs, then per-point propagation."
function fast_rcwa_TE_scan(p::Float32,f::Float32,d::Float32,nr::Float32,ng::Float32,
                           n1::Float32,n2::Float32,wavelengths::Vector{Float32},
                           angles::Vector{Float32},N::Integer,Nc::Integer;
                           backend=:cpu,workers=1,restart_interval=16)
    0 <= Nc <= N || throw(ArgumentError("expected 0 <= Nc <= N"))
    A = te_scan_matrices(p,f,nr,ng,n1,wavelengths,angles,N)
    l,V = te_scan_modes(A,Nc;backend=backend,workers=workers,restart_interval=restart_interval)
    return propagate_te_scan(p,f,d,nr,ng,n1,n2,wavelengths,angles,N,Nc,l,V)
end
