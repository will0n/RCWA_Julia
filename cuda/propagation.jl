function sqrt_m(x::Float32) #modified sqrt for k_{1,zi} and k_{2,zi}
    y::ComplexF32 = 0
    if x>=0
        y = sqrt(x)
    else
        y = -sqrt(complex(x))
    end
    return y
end

# Shared TE/TM propagation. Columns are modes, the last dimension is the scan.
@inline _modal_index(point,W,::Nothing) = point
@inline _modal_index(point,W,offset::Int) = (offset+point-1)%size(W,3)+1

@inline function _mode_factors(value,order,lam,period,depth,theta,n1,n2,::Val{TM}) where TM
    kx = muladd(-Float32(order),lam/period,n1*sin(theta))
    kx2 = kx*kx
    qi = sqrt(ComplexF32(value))
    xi = exp(-(2f0*Float32(pi)/lam)*depth*qi)
    a1 = sqrt_m(n1*n1-kx2)
    a2 = sqrt_m(n2*n2-kx2)
    return qi,xi,TM ? a1/(n1*n1) : a1,TM ? a2/(n2*n2) : a2
end

function te_factors_kernel!(q,x,y1,y2,nc,values,waves,angles,
                            p,d,n1::Float32,n2::Float32,::Val{TM},offset) where {TM}
    z = (Int(blockIdx().x)-1)*Int(blockDim().x)+Int(threadIdx().x)
    k = size(q,1)
    if z <= length(q)
        i = (z-1)%k+1
        point = (z-1)÷k+1
        @inbounds begin
            if isnothing(offset)
                mode,lam,period,depth = point,waves[point],p,d
            else
                mode = (offset+point-1)%length(p)+1
                lam,period,depth = waves,p[mode],d[(offset+point-1)÷length(p)+1]
            end
            theta = angles[mode]
            order = i-(k+1)÷2
            q[i,point],x[i,point],y1[i,point],y2[i,point] =
                _mode_factors(values[i,mode],order,lam,period,depth,theta,n1,n2,Val(TM))
            if i == 1
                nc[point] = TM ? cos(theta)/n1 : n1*cos(theta)
            end
        end
    end
    return
end

function te_boundary_kernel!(AA,rhs,W,EW,q,x,y1,y2,nc,offset)
    z = (Int(blockIdx().x)-1)*Int(blockDim().x)+Int(threadIdx().x)
    k = size(q,1)
    # One thread for each entry of a k x k block.
    if z <= k*k*size(q,2)
        i = (z-1)%k+1
        j = ((z-1)÷k)%k+1
        point = (z-1)÷(k*k)+1
        @inbounds begin
            mode = _modal_index(point,W,offset)
            w = ComplexF32(W[i,j,mode])
            v = ComplexF32(EW[i,j,mode])*q[j,point]
            y1w = ComplexF32(0f0,1f0)*y1[i,point]*w
            y2w = ComplexF32(0f0,1f0)*y2[i,point]*w
            xx = x[j,point]
            AA[i,j,point] = y1w+v
            AA[i,j+k,point] = (y1w-v)*xx
            AA[i+k,j,point] = (y2w-v)*xx
            AA[i+k,j+k,point] = y2w+v
        end
        if j == 1
            @inbounds begin
                rhs[i,1,point] = i == (k+1)÷2 ? ComplexF32(0f0,1f0)*(nc[point]+y1[i,point]) : zero(ComplexF32)
                rhs[i+k,1,point] = zero(ComplexF32)
            end
        end
    end
    return
end

function te_efficiencies_kernel!(DR,DT,W,solution,x,y1,y2,nc,info,offset)
    z = (Int(blockIdx().x)-1)*Int(blockDim().x)+Int(threadIdx().x)
    k = size(DR,1)
    if z <= length(DR)
        i = (z-1)%k+1
        point = (z-1)÷k+1
        @inbounds begin
            vt = zero(ComplexF32)
            vr = zero(ComplexF32)
            mode = _modal_index(point,W,offset)
            for j in 1:k
                a,b = solution[j,1,point],solution[j+k,1,point]
                xx = x[j,point]
                w = W[i,j,mode]
                vt += w*(xx*a+b)
                vr += w*(a+xx*b)
            end
            if i == (k+1)÷2
                vr -= one(ComplexF32)
            end
            dr = abs2(vr)*real(y1[i,point]/nc[point])
            dt = abs2(vt)*real(y2[i,point]/nc[point])
            DR[i,point] = dr
            DT[i,point] = dt
            if !(isfinite(dr) && isfinite(dt))
                # Set a propagation error only if LU has not reported an error.
                CUDA.atomic_cas!(pointer(info,point),Int32(0),Int32(-1))
            end
        end
    end
    return
end

# Solve one RHS from a pivoted LU factorization per block.
# Launch with one block per point. LU and pivots are read-only.
function te_lu_solve_kernel!(AA,rhs,pivots,info,::Val{SHARED}) where {SHARED}
    point = Int(blockIdx().x)
    t,nt = Int(threadIdx().x),Int(blockDim().x)
    n = size(AA,1)
    @inbounds info[point] != 0 && return
    # The ordinary path holds the evolving solution in shared memory. For
    # very large systems operate on the existing RHS in global memory.
    b = SHARED ? CuDynamicSharedArray(ComplexF32,n) : view(rhs,:,1,point)
    bad = false
    @inbounds for i in t:nt:n
        pivot = pivots[i,point]
        bad |= pivot < i || pivot > n
        if SHARED
            b[i] = rhs[i,1,point]
        end
    end
    if sync_threads_or(bad) != 0
        if t == 1
            @inbounds info[point] = Int32(-2)
        end
        return
    end
    # LAPACK-style 1-based swaps must be applied in factorization order.
    if t == 1
        @inbounds for i in 1:n
            pivot = Int(pivots[i,point])
            if pivot != i
                b[i],b[pivot] = b[pivot],b[i]
            end
        end
    end
    sync_threads()
    # Column updates are parallel within a system. Unit diagonal for L.
    for j in 1:n-1
        @inbounds for i in j+t:nt:n
            b[i] -= AA[i,j,point]*b[j]
        end
        sync_threads()
    end
    for j in n:-1:1
        if t == 1
            @inbounds b[j] /= AA[j,j,point]
        end
        sync_threads()
        @inbounds for i in t:nt:j-1
            b[i] -= AA[i,j,point]*b[j]
        end
        sync_threads()
    end
    if SHARED
        @inbounds for i in t:nt:n
            rhs[i,1,point] = b[i]
        end
    end
    return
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
    pivots,info,_ = _cublas.getrf_strided_batched!(AA,true)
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

# Bound per-batch workspace, excluding output, modal storage and vendor scratch.
# Four complex factors, two efficiencies and one incident normalization per point.
function _grid_auto_batch(total::Int,Nc::Int)
    k = 2Nc+1
    bytes = (4*sizeof(ComplexF32)+2*sizeof(Float32))*k + sizeof(Float32)
    cap = 65536
    if Nc > 15
        # cuBLAS additionally stores a 2k-square LU, RHS and pivots.
        bytes += sizeof(ComplexF32)*(4k*k+2k) + sizeof(Int32)*(2k+1)
        cap = 1024
    end
    limit = clamp((16*1024^2)÷bytes,1,cap)
    return min(total,prevpow(2,limit))
end

function _grid_propagate(periods,depths,n1,n2,wave,angles,N,Nc,values,W,ew,orders,batch_size)
    np,nd,k = length(periods),length(depths),2Nc+1
    if 0 <= Nc <= 15
        return _tiled_grid(periods,depths,n1,n2,wave,angles,values,W,ew,
                           orders,batch_size,Val(k <= 11 ? 22 : k <= 19 ? 38 : 62))
    end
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
