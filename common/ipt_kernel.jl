# Iterative perturbation on a rotated central block.
# One threadgroup per matrix. Rejected points require a full eigensolve.
function ipt_kernel!(values,vectors,status,A,firstrow::Int32,iters::Int32,
                     ::Val{N},::Val{K},scratch=nothing, ::Val{L}=Val(0),
                     ::Val{DETAIL}=Val(false)) where {N,K,L,DETAIL}
    p = _point()
    t, nt = Int(_lane()), Int(_width())
    R = size(vectors,1)
    # L=0 retains the five-order path for Metal and legacy comparisons.
    width = L == 0 ? 5 : L
    active = K
    lo = (N-width)÷2 + 1
    B = scratch === nothing ? _shared(Float32,(N,N)) : view(scratch,:,:,p)
    D = _shared(Float32,N)
    Q = _shared(Float32,(max(5,L),max(5,L)))
    T = _shared(Float32,(5,5))
    X = _shared(Float32,(N,K))
    Z = _shared(Float32,(N,K))
    lam = _shared(Float32,K)
    invn = _shared(Float32,K)
    err = _shared(Float32,K)
    G = _shared(Float32,(K,K))
    anchor = _shared(Int32,K)
    selected = _shared(Int32,N)
    dest = _shared(Int32,K)
    if iters <= 0
        if t == 1
            @inbounds status[p] = Int32(1)
        end
        return
    end
    badinput = false
    for z in t:nt:N*N
        i,j = (z-1)%N+1,(z-1)÷N+1
        @inbounds badinput |= !isfinite(A[i,j,p])
    end
    if _any_lane(badinput)
        if t == 1
            @inbounds status[p] = Int32(2)
        end
        return
    end
    if L > 0
        mid = N÷2+1
        @inbounds center = A[mid,mid,p]
        tol = 8f0*eps(Float32)*max(1f0,abs(center))
        @inbounds plus = abs(center-A[mid+1,mid+1,p]) <= tol
        @inbounds minus = abs(center-A[mid-1,mid-1,p]) <= tol
        paired = plus || minus
        active = paired ? K : K-1
        width = paired ? L : L-1
        lo = (N-width)÷2 + 1 + Int(plus)
        # Reuse B as input. Pad an odd central block with a decoupled
        # last eigenvalue so both cases share one Jacobi specialization.
        @inbounds for z in t:nt:L*L
            i,j = (z-1)%L+1,(z-1)÷L+1
            B[i,j] = i <= width && j <= width ? A[lo+i-1,lo+j-1,p] :
                     (i==j ? floatmax(Float32) : 0f0)
        end
        _matrix_barrier(scratch)
        info = _shared(Int32,2)
        jacobi_kernel!(view(D,1:L),Q,info,view(B,1:L,1:L),Int32(1),
                       1f-8,Int32(12),Val(L),Val(L))
        _barrier()
        if info[1] != 0
            t == 1 && (status[p] = Int32(4))
            return
        end
    elseif t == 1
        @inbounds for j in 1:5, i in 1:5
            T[i,j] = A[lo+i-1,lo+j-1,p]
            Q[i,j] = Float32(i==j)
        end
        @inbounds for sweep in 1:8
            done = true
            for u in 1:4, v in u+1:5
                b = T[u,v]
                abs(b) < 1f-8 && continue
                done = false
                tau = (T[v,v]-T[u,u])/(2f0*b)
                tv = abs(tau)>1f10 ? 0.5f0/tau :
                     copysign(1f0,tau)/(abs(tau)+sqrt(1f0+tau*tau))
                c = inv(sqrt(1f0+tv*tv))
                s = tv*c
                T[u,u] -= tv*b
                T[v,v] += tv*b
                T[u,v] = T[v,u] = 0f0
                for j in 1:5
                    if j != u && j != v
                        x,y = T[u,j],T[v,j]
                        T[u,j] = T[j,u] = c*x-s*y
                        T[v,j] = T[j,v] = s*x+c*y
                    end
                    x,y = Q[j,u],Q[j,v]
                    Q[j,u],Q[j,v] = c*x-s*y,s*x+c*y
                end
            end
            done && break
        end
    end
    _barrier()
    # Form the orthogonally transformed matrix. Each thread owns its elements.
    for z in t:nt:N*N
        i,j = (z-1)%N+1,(z-1)÷N+1
        ci,cj = lo <= i < lo+width, lo <= j < lo+width
        @inbounds if ci && cj
            B[i,j] = i==j ? (L == 0 ? T[i-lo+1,j-lo+1] : D[i-lo+1]) : 0f0
        elseif ci
            x = 0f0
            for h in 1:width
                x += Q[h,i-lo+1]*A[lo+h-1,j,p]
            end
            B[i,j] = x
        elseif cj
            x = 0f0
            for h in 1:width
                x += A[i,lo+h-1,p]*Q[h,j-lo+1]
            end
            B[i,j] = x
        else
            B[i,j] = A[i,j,p]
        end
    end
    _matrix_barrier(scratch)
    badfinite = false
    @inbounds for i in t:nt:N
        d = B[i,i]
        D[i] = d
        B[i,i] = 0f0
        badfinite |= !isfinite(d)
    end
    if scratch !== nothing
        _matrix_barrier(scratch)
    end
    if _any_lane(badfinite)
        if t == 1
            @inbounds status[p] = Int32(2)
        end
        return
    end
    @inbounds for i in t:nt:N
        rank = Int32(1)
        for j in 1:N
            rank += (D[j]<D[i] || (D[j]==D[i] && j<i))
        end
        selected[i] = Int32(rank <= active)
        if rank <= active
            anchor[rank] = Int32(i)
        end
    end
    _barrier()
    @inbounds for z in t:nt:N*active
        i,a = (z-1)%N+1,(z-1)÷N+1
        X[i,a] = Float32(i==anchor[a])
    end
    _barrier()
    # Multiplication by the off-diagonal part.
    zero_den = false
    for pass in 0:iters
        @inbounds for z in t:nt:N*active
            i,a = (z-1)%N+1,(z-1)÷N+1
            v = 0f0
            for j in 1:N
                v = muladd(B[i,j],X[j,a],v)
            end
            Z[i,a] = v
        end
        _barrier()
        if pass < iters
            @inbounds for z in t:nt:N*active
                i,a = (z-1)%N+1,(z-1)÷N+1
                h = anchor[a]
                if i == h
                    X[i,a] = 1f0
                else
                    den = (D[h]-D[i])+Z[h,a]
                    zero_den |= den == 0f0
                    X[i,a] = den == 0f0 ? Float32(NaN) : Z[i,a]/den
                end
            end
            _barrier()
        end
    end
    @inbounds for a in t:nt:active
        l,r = 0f0,0f0
        for j in 1:N
            x = X[j,a]
            l = muladd(x,muladd(D[j],x,Z[j,a]),l)
            r += x*x
        end
        lam[a] = r>0f0 ? l/r : Float32(NaN)
        invn[a] = r>0f0 ? inv(sqrt(r)) : Float32(NaN)
    end
    _barrier()
    # Rotate vectors back to the original basis through a separate buffer.
    @inbounds for z in t:nt:N*active
        i,a = (z-1)%N+1,(z-1)÷N+1
        x = X[i,a]
        if lo <= i < lo+width
            x = 0f0
            for j in 1:width
                x += Q[i-lo+1,j]*X[lo+j-1,a]
            end
        end
        Z[i,a] = x*invn[a]
    end
    _barrier()
    @inbounds for z in t:nt:N*active
        i,a = (z-1)%N+1,(z-1)÷N+1
        X[i,a] = Z[i,a]
    end
    _barrier()
    @inbounds for z in t:nt:N*active
        i,a = (z-1)%N+1,(z-1)÷N+1
        ax = 0f0
        for j in 1:N
            ax = muladd(A[i,j,p],X[j,a],ax)
        end
        d = ax-lam[a]*X[i,a]
        Z[i,a] = d*d
    end
    _barrier()
    @inbounds for a in t:nt:active
        e = 0f0
        for i in 1:N
            e += Z[i,a]
        end
        err[a] = sqrt(e)
    end
    @inbounds for z in t:nt:active*active
        a,b = (z-1)%active+1,(z-1)÷active+1
        g = 0f0
        for i in 1:N
            g = muladd(X[i,a],X[i,b],g)
        end
        g -= Float32(a==b)
        G[a,b] = g*g
    end
    _barrier()
    nonfinite = residual = overlap = gram = bound = false
    @inbounds for a in t:nt:active
        nonfinite |= !(isfinite(lam[a]) && isfinite(invn[a]) && isfinite(err[a]))
        residual |= !(err[a]<8f-5)
        pos = 1
        for b in 1:active
            pos += (lam[b]<lam[a] || (lam[b]==lam[a] && b<a))
            if a != b
                overlap |= !(abs(lam[b]-lam[a]) > err[a]+err[b]+2f-5)
            end
        end
        dest[a] = Int32(pos)
    end
    if t == 1
        g = 0f0
        @inbounds for b in 1:active, a in 1:active
            g += G[a,b]
        end
        gram |= !(g < 4f-8)
    end
    # Interlacing and Gershgorin on the complement of the active anchors.
    # Reject if the lower bound cannot exclude another lower eigenvalue.
    @inbounds for i in t:nt:N
        if selected[i] == 0
            edge = D[i]
            for j in 1:N
                if j != i && selected[j] == 0
                    edge -= abs(B[i,j])
                end
            end
            for a in 1:active
                bound |= !(lam[a]+err[a]+1f-4 < edge)
            end
        end
    end
    # Report the first failed check in a fixed priority order.
    reason = if !DETAIL
        _any_lane(nonfinite | residual | overlap | gram | bound) ? 1 : 0
    elseif _any_lane(zero_den)
        10
    elseif _any_lane(nonfinite)
        5
    elseif _any_lane(residual)
        6
    elseif _any_lane(overlap)
        7
    elseif _any_lane(gram)
        8
    elseif _any_lane(bound)
        9
    else
        0
    end
    rejected = reason != 0
    if t == 1
        @inbounds status[p] = Int32(reason)
    end
    if !rejected
        @inbounds for a in t:nt:active
            if dest[a] <= size(values,1)
                values[dest[a],p] = lam[a]
            end
        end
        @inbounds for z in t:nt:R*active
            i,a = (z-1)%R+1,(z-1)÷R+1
            if dest[a] <= size(values,1)
                vectors[i,dest[a],p] = X[Int(firstrow)+i-1,a]
            end
        end
    end
    return
end
