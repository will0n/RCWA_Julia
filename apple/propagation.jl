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

# Partial pivoting. Each lane updates complete columns, including the RHS.
# The eliminated column is read-only until the next pivot. No pivot array
# or separate forward substitution is needed for a single RHS.
function _metal_boundary!(dr,dt,info,scratch,W,EW,q,x,y1,y2,nc,shared::Val{SHARED},
                          periods_count=0,offset=0) where SHARED
    b = Int(threadgroup_position_in_grid_1d())
    mode = periods_count == 0 ? b : (offset+b-1)%periods_count+1
    t,nt = Int(thread_position_in_threadgroup_1d()),Int(threads_per_threadgroup_1d())
    k = size(q,1)
    n,center = 2k,k÷2+1
    A = SHARED ? MtlThreadGroupArray(ComplexF32,(62,63)) : view(scratch,:,:,b)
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
    _system_barrier(shared)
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
                              wave,n1,n2,P,offset,::Val{TM}) where TM
    z = Int(thread_position_in_grid_1d())
    if z <= length(q)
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

function _metal_grid_gather!(out_r,out_t,dr,dt,indices,total,offset)
    z = Int(thread_position_in_grid_1d())
    count = size(dr,2)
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
    for offset in 0:Int(batch_size):total-1
        count = min(Int(batch_size),total-offset)
        q = MtlArray{ComplexF32}(undef,k,count)
        x,y1,y2 = similar(q),similar(q),similar(q)
        nc = MtlArray{Float32}(undef,count)
        info = MtlArray{Int32}(undef,count)
        dr = MtlArray{Float32}(undef,k,count)
        dt = similar(dr)
        scratch = shared ? nothing : MtlArray{ComplexF32}(undef,2k,2k+1,count)
        @metal threads=128 groups=cld(length(q),128) _metal_grid_factors!(
            q,x,y1,y2,nc,values,pp,dd,aa,wave,Float32(n1),Float32(n2),P,offset,Val(tm))
        @metal threads=min(128,32*cld(2k,32)) groups=count _metal_boundary!(
            dr,dt,info,scratch,W,field,q,x,y1,y2,nc,Val(shared),P,offset)
        for (b,code) in pairs(Array(info))
            code > 0 && error("singular boundary matrix at grid point $(offset+b) (pivot $code)")
            code < 0 && error("nonfinite propagation at grid point $(offset+b)")
        end
        @metal threads=128 groups=cld(count*length(orders),128) _metal_grid_gather!(
            out_r,out_t,dr,dt,indices,total,offset)
    end
    return out_r,out_t
end
