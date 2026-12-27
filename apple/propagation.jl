# One threadgroup owns the augmented boundary system of one scan point.
# Keep the common small-Nc case in threadgroup memory. Larger systems use
# the same elimination in device memory, with no per-point host transfers.
@inline function _system_barrier(::Val{SHARED}) where SHARED
    threadgroup_barrier(SHARED ? Metal.MemoryFlagThreadGroup : Metal.MemoryFlagDevice)
end

function _metal_factors!(q,x,y1,y2,nc,values,waves,angles,p,d,n1,n2,::Val{TM}) where TM
    z = Int(thread_position_in_grid_1d())
    if z <= length(q)
        k = size(q,1)
        b = (z-1)÷k+1
        order = (z-1)%k-k÷2
        @inbounds begin
            λ,θ = waves[b],angles[b]
            kx = muladd(-Float32(order),λ/p,n1*sin(θ))
            a1,a2 = sqrt_m(n1*n1-kx*kx),sqrt_m(n2*n2-kx*kx)
            y1[z] = TM ? a1/(n1*n1) : a1
            y2[z] = TM ? a2/(n2*n2) : a2
            if order == 0
                nc[b] = TM ? cos(θ)/n1 : n1*cos(θ)
            end
            v = values[z]
            s = sqrt(abs(v))
            phase = -(2f0*Float32(pi)/λ)*d*s
            q[z] = v >= 0 ? ComplexF32(s,0) : ComplexF32(0,s)
            x[z] = v >= 0 ? ComplexF32(exp(phase),0) : ComplexF32(cos(phase),sin(phase))
        end
    end
    return
end

# The first SIMD group reduces at most 62 candidates. Match the serial
# pivot rule on ties (first row), ignoring zero and NaN magnitudes.
@inline function _grid_pivot(A,j,n,t)
    best,row = 0f0,Int32(0)
    i = j+t-1
    if i <= n
        a = @inbounds abs2(A[i,j])
        if a > best
            best,row = a,Int32(i)
        end
    end
    if i+32 <= n
        a = @inbounds abs2(A[i+32,j])
        if a > best
            best,row = a,Int32(i+32)
        end
    end
    delta = Int32(16)
    while delta > 0
        a = simd_shuffle_down(best,delta)
        r = simd_shuffle_down(row,delta)
        if t <= delta && (a > best || (a == best && r < row))
            best,row = a,r
        end
        delta >>= 1
    end
    return row
end

# Separate the row swap from the trailing update. Each lane reuses a
# pivot-column entry across a stripe of the remaining matrix.
@inline function _grid_eliminate!(A,pivot,n,t,nt)
    ratios = MtlThreadGroupArray(ComplexF32,63)
    @inbounds for j in 1:n
        if t <= 32
            p = _grid_pivot(A,j,n,t)
            t == 1 && (pivot[1] = p)
        end
        threadgroup_barrier(Metal.MemoryFlagThreadGroup)
        row = Int(pivot[1])
        row == 0 && return Int32(j)
        diag = A[row,j]
        col = j+t
        if col <= n+1
            top = A[row,col]
            A[row,col] = A[j,col]
            A[j,col] = top
            ratios[col] = top*conj(diag)/abs2(diag)
        end
        threadgroup_barrier(Metal.MemoryFlagThreadGroup)
        i = j+1+(t-1)%32
        if i <= n
            v = A[i == row ? j : i,j]
            u = i+32 <= n ? A[i+32 == row ? j : i+32,j] : zero(ComplexF32)
            c = j+1+(t-1)÷32
            step = nt÷32
            while c <= n+1
                r = ratios[c]
                A[i,c] -= v*r
                if i+32 <= n
                    A[i+32,c] -= u*r
                end
                c += step
            end
        end
        threadgroup_barrier(Metal.MemoryFlagThreadGroup)
        t == 1 && (A[j,j] = diag)
    end
    return Int32(0)
end

# Partial pivoting. CAP selects the tiled grid kernel. The general path
# updates complete columns, including the RHS, one per lane.
# The eliminated column is read-only until the next pivot. No pivot array
# or separate forward substitution is needed for a single RHS.
function _metal_boundary!(dr,dt,info,scratch,W,EW,q,x,y1,y2,nc,shared::Val{SHARED},
                          periods_count=0,offset=0,::Val{CAP}=Val(0)) where {SHARED,CAP}
    b = Int(threadgroup_position_in_grid_1d())
    mode = periods_count == 0 ? b : (offset+b-1)%periods_count+1
    t,nt = Int(thread_position_in_threadgroup_1d()),Int(threads_per_threadgroup_1d())
    k = size(q,1)
    n,center = 2k,k÷2+1
    capacity = CAP > 0 ? CAP : 62
    A = SHARED ? MtlThreadGroupArray(ComplexF32,(capacity,capacity+1)) : view(scratch,:,:,b)
    tiled = CAP > 0 && threads_per_simdgroup() == 32
    pivot = MtlThreadGroupArray(Int32,1)
    @inbounds for z in t:nt:k*k
        i,j = (z-1)%k+1,(z-1)÷k+1
        w,v = W[i,j,mode],EW[i,j,mode]*q[j,b]
        a = ComplexF32(0,1)*y1[i,b]*w
        c = ComplexF32(0,1)*y2[i,b]*w
        A[i,j],A[i,j+k] = a+v,(a-v)*x[j,b]
        A[i+k,j],A[i+k,j+k] = (c-v)*x[j,b],c+v
        if j == 1
            A[i,n+1] = i == center ? ComplexF32(0,1)*(nc[b]+y1[i,b]) : zero(ComplexF32)
            A[i+k,n+1] = zero(ComplexF32)
        end
    end
    _system_barrier(shared)
    if tiled
        code = _grid_eliminate!(A,pivot,n,t,nt)
        if code != 0
            t == 1 && (@inbounds info[b] = code)
            return
        end
    else
        @inbounds for j in 1:n
            if t == 1
                best,row = 0f0,0
                for i in j:n
                    a = abs2(A[i,j])
                    if a > best
                        row,best = i,a
                    end
                end
                pivot[1] = Int32(row)
                if row == 0
                    info[b] = Int32(j)
                end
            end
            threadgroup_barrier(Metal.MemoryFlagThreadGroup)
            row = Int(pivot[1])
            row == 0 && return
            diag = A[row,j]
            for col in j+t:nt:n+1
                top = A[row,col]
                A[row,col] = A[j,col]
                A[j,col] = top
                ratio = top*conj(diag)/abs2(diag)
                for i in j+1:n
                    A[i,col] -= A[i == row ? j : i,j]*ratio
                end
            end
            # Store the pivot on the diagonal only after the column has been read.
            _system_barrier(shared)
            if t == 1
                A[j,j] = diag
            end
            threadgroup_barrier(Metal.MemoryFlagThreadGroup)
        end
    end
    _system_barrier(shared)
    if tiled
        # One SIMD group can update both halves of the RHS in order.
        if t <= 32
            @inbounds for j in n:-1:1
                a = A[j,j]
                v = A[j,n+1]*conj(a)/abs2(a)
                simdgroup_barrier(Metal.MemoryFlagThreadGroup)
                if t < j
                    A[t,n+1] -= A[t,j]*v
                end
                if t+32 < j
                    A[t+32,n+1] -= A[t+32,j]*v
                end
                t == 1 && (A[j,n+1] = v)
                simdgroup_barrier(Metal.MemoryFlagThreadGroup)
            end
        end
    else
        @inbounds for j in n:-1:1
            a = A[j,j]
            v = A[j,n+1]*conj(a)/abs2(a)
            for i in t:nt:j-1
                A[i,n+1] -= A[i,j]*v
            end
            _system_barrier(shared)
            if t == 1
                A[j,n+1] = v
            end
        end
    end
    _system_barrier(shared)
    @inbounds for i in t:nt:k
        vr,vt = zero(ComplexF32),zero(ComplexF32)
        for j in 1:k
            a,c = A[j,n+1],A[j+k,n+1]
            vr += W[i,j,mode]*(a+x[j,b]*c)
            vt += W[i,j,mode]*(x[j,b]*a+c)
        end
        vr -= Float32(i == center)
        dr[i,b] = abs2(vr)*real(y1[i,b])/nc[b]
        dt[i,b] = abs2(vt)*real(y2[i,b])/nc[b]
    end
    threadgroup_barrier(Metal.MemoryFlagDevice)
    if t == 1
        code = Int32(0)
        @inbounds for i in 1:k
            if !(isfinite(dr[i,b]) && isfinite(dt[i,b]))
                code = Int32(-1)
            end
        end
        @inbounds info[b] = code
    end
    return
end

_device(a::MtlArray{Float32}) = a
_device(a) = MtlArray{Float32}(a)

function _propagate_scan(p,d,n1,n2,waves,angles,N,Nc,values,vectors,ew)
    _check_scan(waves,angles,N,Nc)
    k,batch = 2Int(Nc)+1,length(waves)
    size(values) == (k,batch) && size(vectors) == (k,k,batch) ||
        throw(DimensionMismatch("expected modes of size ($k,$batch) and ($k,$k,$batch)"))
    tm = !isnothing(ew)
    tm && size(ew) != size(vectors) && throw(DimensionMismatch("invalid TM field size"))
    l,W = _device(values),_device(vectors)
    EW = tm ? _device(ew) : W
    q = MtlArray{ComplexF32}(undef,k,batch)
    x,y1,y2 = similar(q),similar(q),similar(q)
    nc = MtlArray{Float32}(undef,batch)
    info = MtlArray{Int32}(undef,batch)
    dr,dt = similar(l),similar(l)
    shared = k <= 31
    scratch = shared ? nothing : MtlArray{ComplexF32}(undef,2k,2k+1,batch)
    @metal threads=128 groups=cld(length(q),128) _metal_factors!(
        q,x,y1,y2,nc,l,_device(waves),_device(angles),p,d,n1,n2,Val(tm))
    @metal threads=min(128,32*cld(2k,32)) groups=batch _metal_boundary!(
        dr,dt,info,scratch,W,EW,q,x,y1,y2,nc,Val(shared))
    for (b,code) in pairs(Array(info))
        code > 0 && error("singular boundary matrix at point $b (pivot $code)")
        code < 0 && error("nonfinite propagation at point $b")
    end
    return dr,dt
end

function propagate_te_scan(p,f,d,nr,ng,n1,n2,waves,angles,N,Nc,values,vectors)
    _propagate_scan(p,d,n1,n2,waves,angles,N,Nc,values,vectors,nothing)
end

# Period varies fastest. Angles are paired with periods and reused at each depth.
function _metal_grid_factors!(q,x,y1,y2,nc,values,periods,depths,angles,
                              wave,n1,n2,P,offset,count,::Val{TM}) where TM
    z = Int(thread_position_in_grid_1d())
    if z <= size(q,1)*count
        k = size(q,1)
        b = (z-1)÷k+1
        g = offset+b-1
        mode,depth = g%P+1,g÷P+1
        order = (z-1)%k-k÷2
        @inbounds begin
            theta = angles[mode]
            kx = muladd(-Float32(order),wave/periods[mode],n1*sin(theta))
            a1,a2 = sqrt_m(n1*n1-kx*kx),sqrt_m(n2*n2-kx*kx)
            y1[z] = TM ? a1/(n1*n1) : a1
            y2[z] = TM ? a2/(n2*n2) : a2
            if order == 0
                nc[b] = TM ? cos(theta)/n1 : n1*cos(theta)
            end
            v = values[(z-1)%k+1,mode]
            s = sqrt(abs(v))
            phase = -(2f0*Float32(pi)/wave)*depths[depth]*s
            q[z] = v >= 0 ? ComplexF32(s,0) : ComplexF32(0,s)
            x[z] = v >= 0 ? ComplexF32(exp(phase),0) : ComplexF32(cos(phase),sin(phase))
        end
    end
    return
end

function _metal_grid_gather!(out_r,out_t,dr,dt,indices,total,offset,count)
    z = Int(thread_position_in_grid_1d())
    if z <= count*length(indices)
        b,order = (z-1)%count+1,(z-1)÷count+1
        @inbounds begin
            i = indices[order]
            dest = offset+b+(order-1)*total
            out_r[dest] = dr[i,b]
            out_t[dest] = dt[i,b]
        end
    end
    return
end

# One reusable allocation on the Metal queue, including the final tail.
# 8192 systems keeps even Nc=15 below 10 MiB. Larger systems also need
# an augmented complex matrix per point in device memory.
function _grid_auto_batch(total::Int,Nc::Int)
    Nc <= 15 && return min(total,8192)
    k=2Nc+1
    bytes=40k+4+8*(2k)*(2k+1)
    min(total,1024,max(1,(64<<20)÷bytes))
end

"""Propagate a period/depth grid using one modal solution per period."""
function _grid_propagate(periods::Vector{Float32},depths::Vector{Float32},n1,n2,
                         wave::Float32,angles::Vector{Float32},N,Nc,
                         values,W,EW,orders::Vector{Int},batch_size::Integer)
    P,D = length(periods),length(depths)
    P > 0 && D > 0 && length(angles) == P ||
        throw(ArgumentError("expected nonempty periods and depths with one angle per period"))
    0 <= Nc <= N || throw(ArgumentError("expected 0 <= Nc <= N"))
    batch_size > 0 || throw(ArgumentError("batch_size must be positive"))
    all(x -> isfinite(x) && x > 0,periods) &&
        all(isfinite,depths) && all(isfinite,angles) &&
        isfinite(wave) && wave > 0 || throw(ArgumentError("invalid grid parameters"))
    all(o -> -Nc <= o <= Nc,orders) ||
        throw(ArgumentError("requested orders must lie in -Nc:Nc"))
    k = 2Int(Nc)+1
    size(values) == (k,P) && size(W) == (k,k,P) ||
        throw(DimensionMismatch("expected one set of modes per period"))
    tm = EW !== nothing
    tm && size(EW) != size(W) && throw(DimensionMismatch("invalid TM field size"))
    values,W = _device(values),_device(W)
    field = tm ? _device(EW) : W
    out_r = MtlArray{Float32}(undef,P,D,length(orders))
    out_t = similar(out_r)
    isempty(orders) && return out_r,out_t
    pp,dd,aa = _device(periods),_device(depths),_device(angles)
    indices = MtlArray(Int32.(orders .+ (Int(Nc)+1)))
    total = P*D
    shared = k <= 31
    # Bound scratch by one batch. Commands on this queue consume each
    # batch before the next one reuses its buffers. One SIMD group per
    # small system needs only the actual augmented matrix, not 62 rows.
    cap = !shared ? 0 : k < 11 ? 2k : k == 11 ? 22 : k <= 19 ? 38 : 62
    threads = cap == 0 ? min(128,32*cld(2k,32)) : cap < 22 ? 32 : cap == 62 ? 320 : 128
    info = MtlArray{Int32}(undef,total)
    batch = min(Int(batch_size),total)
    q = MtlArray{ComplexF32}(undef,k,batch)
    x,y1,y2 = similar(q),similar(q),similar(q)
    nc = MtlArray{Float32}(undef,batch)
    dr = MtlArray{Float32}(undef,k,batch)
    dt = similar(dr)
    scratch = shared ? nothing : MtlArray{ComplexF32}(undef,2k,2k+1,batch)
    for offset in 0:batch:total-1
        count = min(batch,total-offset)
        codes = view(info,offset+1:offset+count)
        @metal threads=128 groups=cld(k*count,128) _metal_grid_factors!(
            q,x,y1,y2,nc,values,pp,dd,aa,wave,Float32(n1),Float32(n2),P,offset,count,Val(tm))
        @metal threads=threads groups=count _metal_boundary!(
            dr,dt,codes,scratch,W,field,q,x,y1,y2,nc,Val(shared),P,offset,Val(cap))
        @metal threads=128 groups=cld(count*length(orders),128) _metal_grid_gather!(
            out_r,out_t,dr,dt,indices,total,offset,count)
    end
    # Read status once, preserving the first failing global point.
    for (point,code) in pairs(Array(info))
        code > 0 && error("singular boundary matrix at grid point $point (pivot $code)")
        code < 0 && error("nonfinite propagation at grid point $point")
    end
    return out_r,out_t
end
