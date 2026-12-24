# One block solves a single complex augmented system (at most 62 rows).
# All lanes in warp zero participate, even at the last pivot.
@inline function _warp_pivot(A,j,n,lane)
    best,row = 0f0,Int32(0)
    @inbounds for i in j+lane:Int32(32):n
        a = A[i,j]
        score = abs(real(a))+abs(imag(a))
        if score > best
            best,row = score,Int32(i)
        end
    end
    delta = Int32(16)
    while delta > 0
        score = shfl_down_sync(0xffffffff,best,delta)
        candidate = shfl_down_sync(0xffffffff,row,delta)
        if lane < delta && (score > best || (score == best && candidate < row))
            best,row = score,candidate
        end
        delta >>= 1
    end
    return row
end

function _tiled_boundary!(dr,dt,info,W,EW,q,x,y1,y2,nc,offset,::Val{CAP}) where CAP
    A = CuStaticSharedArray(ComplexF32,(CAP,CAP+1))
    ratios = CuStaticSharedArray(ComplexF32,CAP+1)
    diagonal = CuStaticSharedArray(ComplexF32,CAP)
    pivot = CuStaticSharedArray(Int32,1)
    t,nt,b = threadIdx().x,blockDim().x,blockIdx().x
    one,warp = Int32(1),Int32(32)
    k = Int32(size(q,1))
    n,center = k+k,(k+one)÷Int32(2)
    mode = _modal_index(b,W,offset)
    lane = (t-one)%warp
    @inbounds for z in t:nt:k*k
        i,j = (z-one)%k+one,(z-one)÷k+one
        w,v = W[i,j,mode],EW[i,j,mode]*q[j,b]
        a = ComplexF32(0,1)*y1[i,b]*w
        c = ComplexF32(0,1)*y2[i,b]*w
        A[i,j],A[i,j+k] = a+v,(a-v)*x[j,b]
        A[i+k,j],A[i+k,j+k] = (c-v)*x[j,b],c+v
        if j == one
            A[i,n+one] = i == center ? ComplexF32(0,1)*(nc[b]+y1[i,b]) : zero(ComplexF32)
            A[i+k,n+one] = zero(ComplexF32)
        end
    end
    sync_threads()
    @inbounds for j in one:n
        if t <= warp
            p = _warp_pivot(A,j,n,lane)
            t == one && (pivot[1] = p)
        end
        sync_threads()
        row = pivot[1]
        if row == 0
            t == one && (info[offset+b] = j)
            return
        end
        # Leave column j intact for the trailing update. The pivot entry
        # has its own storage so no lane races with a read of the old row.
        diag = A[row,j]
        t == one && (diagonal[j] = diag)
        col = j+t
        if col <= n+one
            top = A[row,col]
            A[row,col] = A[j,col]
            A[j,col] = top
            ratios[col] = top/diag
        end
        sync_threads()
        # Each warp traverses a stripe of columns; adjacent lanes update
        # adjacent rows. The RHS is an ordinary trailing column.
        i = j+one+lane
        if i <= n
            v = A[i == row ? j : i,j]
            u = i+warp <= n ? A[i+warp == row ? j : i+warp,j] : zero(ComplexF32)
            c = j+one+(t-one)÷warp
            while c <= n+one
                r = ratios[c]
                A[i,c] -= v*r
                if i+warp <= n
                    A[i+warp,c] -= u*r
                end
                c += nt÷warp
            end
        end
        sync_threads()
    end
    if t <= warp
        @inbounds for j in n:-one:one
            v = A[j,n+one]/diagonal[j]
            sync_warp()
            if t < j
                A[t,n+one] -= A[t,j]*v
            end
            if t+warp < j
                A[t+warp,n+one] -= A[t+warp,j]*v
            end
            t == one && (A[j,n+one] = v)
            sync_warp()
        end
    end
    sync_threads()
    bad = false
    @inbounds if t <= k
        vr,vt = zero(ComplexF32),zero(ComplexF32)
        for j in one:k
            a,c = A[j,n+one],A[j+k,n+one]
            vr += W[t,j,mode]*(a+x[j,b]*c)
            vt += W[t,j,mode]*(x[j,b]*a+c)
        end
        vr -= Float32(t==center)
        r = abs2(vr)*real(y1[t,b]/nc[b])
        s = abs2(vt)*real(y2[t,b]/nc[b])
        dr[t,b],dt[t,b] = r,s
        bad = !(isfinite(r) && isfinite(s))
    end
    failed = sync_threads_or(bad)
    if t == one
        @inbounds info[offset+b] = failed == 0 ? Int32(0) : Int32(-1)
    end
    return
end

# For a scalar call, keep the four modal factors in shared memory too.
# Pass the wavelength and incidence by value and launch just one block.
function _single_boundary!(dr,dt,info,W,EW,values,p,d,n1,n2,wave,angle,
                           tm::Val{TM},cap::Val{CAP}) where {TM,CAP}
    k = size(values,1)
    stride = k*sizeof(ComplexF32)
    q  = CuDynamicSharedArray(ComplexF32,(k,1),0)
    x  = CuDynamicSharedArray(ComplexF32,(k,1),stride)
    y1 = CuDynamicSharedArray(ComplexF32,(k,1),2stride)
    y2 = CuDynamicSharedArray(ComplexF32,(k,1),3stride)
    nc = CuStaticSharedArray(Float32,1)
    i = threadIdx().x
    @inbounds if i <= k
        q[i],x[i],y1[i],y2[i] = _mode_factors(values[i],i-(k+1)÷2,
                                              wave,p,d,angle,n1,n2,tm)
        i == 1 && (nc[1] = TM ? cos(angle)/n1 : n1*cos(angle))
    end
    sync_threads()
    _tiled_boundary!(dr,dt,info,W,EW,q,x,y1,y2,nc,0,cap)
    return
end

function _propagate_single(p,d,n1,n2,wave,angle,N,Nc,values,vectors,ew,boundary)
    boundary in (:auto,:tiled,:cublas) || throw(ArgumentError("unknown boundary solver $boundary"))
    if boundary === :cublas || (boundary === :auto && Nc > 15)
        r,t = _propagate_scan(p,d,n1,n2,[wave],[angle],N,Nc,values,vectors,ew)
        return vec(r),vec(t)
    end
    Nc <= 15 || throw(ArgumentError("tiled boundary solver requires Nc ≤ 15"))
    k = 2Int(Nc)+1
    v,W = _te_device_array(values),_te_device_array(vectors)
    tm = !isnothing(ew)
    EW = tm ? _te_device_array(ew) : W
    dr = CuVector{Float32}(undef,k)
    dt = similar(dr)
    info = CuVector{Int32}(undef,1)
    cap = Val(k <= 11 ? 22 : k <= 19 ? 38 : 62)
    threads = k <= 11 ? 64 : k <= 19 ? 128 : 320
    bytes = 4k*sizeof(ComplexF32)
    @cuda threads=threads blocks=1 shmem=bytes _single_boundary!(
        dr,dt,info,W,EW,v,p,d,n1,n2,wave,angle,Val(tm),cap)
    code = only(Array(info))
    pol = tm ? "TM" : "TE"
    code > 0 && error("singular $pol boundary matrix at point 1 (pivot $code)")
    code < 0 && error("nonfinite $pol propagation at point 1 (info=$code)")
    return dr,dt
end

function _tiled_grid(periods,depths,n1,n2,wave,angles,values,W,ew,orders,batch_size,
                     cap::Val{CAP}) where CAP
    np,nd,k = length(periods),length(depths),size(values,1)
    total = np*nd
    limit = min(batch_size,total)
    R = CuMatrix{Float32}(undef,total,length(orders))
    T = similar(R)
    ps,ds,theta = CuArray(periods),CuArray(depths),CuArray(angles)
    rows = CuArray(Int32.(orders .+ (k÷2+1)))
    info = CuVector{Int32}(undef,total)
    buffers = (ntuple(_->CuMatrix{ComplexF32}(undef,k,limit),4)...,
               CuMatrix{Float32}(undef,k,limit),CuMatrix{Float32}(undef,k,limit))
    normbuf = CuVector{Float32}(undef,limit)
    # Multiples of a warp; see benchmarks/cuda_grid_tune.jl. A warp handles
    # one stripe, so assigning too many warps idles lanes on small systems.
    threads = CAP == 22 ? 64 : CAP == 38 ? 128 : 320
    for offset in 0:limit:total-1
        count = min(limit,total-offset)
        q,x,y1,y2,r,t = map(a->view(a,:,1:count),buffers)
        nc = view(normbuf,1:count)
        @cuda threads=128 blocks=cld(k*count,128) te_factors_kernel!(
            q,x,y1,y2,nc,values,wave,theta,ps,ds,n1,n2,Val(!isnothing(ew)),offset)
        @cuda threads=threads blocks=count _tiled_boundary!(
            r,t,info,W,something(ew,W),q,x,y1,y2,nc,offset,cap)
        @cuda threads=128 blocks=cld(count*length(orders),128) _grid_store!(
            R,T,r,t,rows,offset)
    end
    pol = isnothing(ew) ? "TE" : "TM"
    for (point,code) in pairs(Array(info))
        code > 0 && error("singular $pol boundary matrix at grid point $point (pivot $code)")
        code < 0 && error("nonfinite $pol propagation at grid point $point")
    end
    return reshape(R,np,nd,:),reshape(T,np,nd,:)
end
