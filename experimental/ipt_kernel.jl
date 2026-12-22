# Iterative perturbation on a rotated central 5x5 block.
# One CUDA block per matrix. Rejected points require a full eigensolve.
function ipt_kernel!(values,vectors,status,A,firstrow::Int32,iters::Int32,
                     ::Val{N},::Val{K}) where {N,K}
    p = blockIdx().x
    t, nt = Int(threadIdx().x), Int(blockDim().x)
    R = size(vectors,1)
    lo = (N-5)÷2 + 1
    B = CuStaticSharedArray(Float32,(N,N))
    D = CuStaticSharedArray(Float32,N)
    Q = CuStaticSharedArray(Float32,(5,5))
    T = CuStaticSharedArray(Float32,(5,5))
    X = CuStaticSharedArray(Float32,(N,K))
    Z = CuStaticSharedArray(Float32,(N,K))
    lam = CuStaticSharedArray(Float32,K)
    invn = CuStaticSharedArray(Float32,K)
    err = CuStaticSharedArray(Float32,K)
    G = CuStaticSharedArray(Float32,(K,K))
    anchor = CuStaticSharedArray(Int32,K)
    selected = CuStaticSharedArray(Int32,N)
    dest = CuStaticSharedArray(Int32,K)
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
    if sync_threads_or(badinput) != 0
        if t == 1
            @inbounds status[p] = Int32(2)
        end
        return
    end
    if t == 1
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
    sync_threads()
    # Form the orthogonally transformed matrix. Each thread owns its elements.
    for z in t:nt:N*N
        i,j = (z-1)%N+1,(z-1)÷N+1
        ci,cj = lo <= i < lo+5, lo <= j < lo+5
        @inbounds if ci && cj
            B[i,j] = i==j ? T[i-lo+1,j-lo+1] : 0f0
        elseif ci
            x = 0f0
            for h in 1:5
                x += Q[h,i-lo+1]*A[lo+h-1,j,p]
            end
            B[i,j] = x
        elseif cj
            x = 0f0
            for h in 1:5
                x += A[i,lo+h-1,p]*Q[h,j-lo+1]
            end
            B[i,j] = x
        else
            B[i,j] = A[i,j,p]
        end
    end
    sync_threads()
    badfinite = false
    @inbounds for i in t:nt:N
        d = B[i,i]
        D[i] = d
        B[i,i] = 0f0
        badfinite |= !isfinite(d)
    end
    if sync_threads_or(badfinite) != 0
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
        selected[i] = Int32(rank <= K)
        if rank <= K
            anchor[rank] = Int32(i)
        end
    end
    sync_threads()
    @inbounds for z in t:nt:N*K
        i,a = (z-1)%N+1,(z-1)÷N+1
        X[i,a] = Float32(i==anchor[a])
    end
    sync_threads()
    # Multiplication by the off-diagonal part.
    for pass in 0:iters
        @inbounds for z in t:nt:N*K
            i,a = (z-1)%N+1,(z-1)÷N+1
            v = 0f0
            for j in 1:N
                v = muladd(B[i,j],X[j,a],v)
            end
            Z[i,a] = v
        end
        sync_threads()
        if pass < iters
            @inbounds for z in t:nt:N*K
                i,a = (z-1)%N+1,(z-1)÷N+1
                h = anchor[a]
                if i == h
                    X[i,a] = 1f0
                else
                    den = (D[h]-D[i])+Z[h,a]
                    X[i,a] = den == 0f0 ? Float32(NaN) : Z[i,a]/den
                end
            end
            sync_threads()
        end
    end
    @inbounds for a in t:nt:K
        l,r = 0f0,0f0
        for j in 1:N
            x = X[j,a]
            l = muladd(x,muladd(D[j],x,Z[j,a]),l)
            r += x*x
        end
        lam[a] = r>0f0 ? l/r : Float32(NaN)
        invn[a] = r>0f0 ? inv(sqrt(r)) : Float32(NaN)
    end
    sync_threads()
    # Rotate vectors back to the original basis through a separate buffer.
    @inbounds for z in t:nt:N*K
        i,a = (z-1)%N+1,(z-1)÷N+1
        x = X[i,a]
        if lo <= i < lo+5
            x = 0f0
            for j in 1:5
                x += Q[i-lo+1,j]*X[lo+j-1,a]
            end
        end
        Z[i,a] = x*invn[a]
    end
    sync_threads()
    @inbounds for z in t:nt:N*K
        i,a = (z-1)%N+1,(z-1)÷N+1
        X[i,a] = Z[i,a]
    end
    sync_threads()
    @inbounds for z in t:nt:N*K
        i,a = (z-1)%N+1,(z-1)÷N+1
        ax = 0f0
        for j in 1:N
            ax = muladd(A[i,j,p],X[j,a],ax)
        end
        d = ax-lam[a]*X[i,a]
        Z[i,a] = d*d
    end
    sync_threads()
    @inbounds for a in t:nt:K
        e = 0f0
        for i in 1:N
            e += Z[i,a]
        end
        err[a] = sqrt(e)
    end
    @inbounds for z in t:nt:K*K
        a,b = (z-1)%K+1,(z-1)÷K+1
        g = 0f0
        for i in 1:N
            g = muladd(X[i,a],X[i,b],g)
        end
        g -= Float32(a==b)
        G[a,b] = g*g
    end
    sync_threads()
    bad = false
    @inbounds for a in t:nt:K
        bad |= !(isfinite(lam[a]) && isfinite(invn[a]) && err[a]<8f-5)
        pos = 1
        for b in 1:K
            pos += (lam[b]<lam[a] || (lam[b]==lam[a] && b<a))
            if a != b
                bad |= !(abs(lam[b]-lam[a]) > err[a]+err[b]+2f-5)
            end
        end
        dest[a] = Int32(pos)
    end
    if t == 1
        g = 0f0
        @inbounds for b in 1:K, a in 1:K
            g += G[a,b]
        end
        bad |= !(g < 4f-8)
    end
    # Interlacing and Gershgorin on the complement of the K anchors.
    # Reject if the lower bound cannot exclude another lower eigenvalue.
    @inbounds for i in t:nt:N
        if selected[i] == 0
            edge = D[i]
            for j in 1:N
                if j != i && selected[j] == 0
                    edge -= abs(B[i,j])
                end
            end
            for a in 1:K
                bad |= !(lam[a]+err[a]+1f-4 < edge)
            end
        end
    end
    rejected = sync_threads_or(bad) != 0
    if t == 1
        @inbounds status[p] = rejected ? Int32(1) : Int32(0)
    end
    if !rejected
        @inbounds for a in t:nt:K
            if dest[a] <= size(values,1)
                values[dest[a],p] = lam[a]
            end
        end
        @inbounds for z in t:nt:R*K
            i,a = (z-1)%R+1,(z-1)÷R+1
            if dest[a] <= size(values,1)
                vectors[i,dest[a],p] = X[Int(firstrow)+i-1,a]
            end
        end
    end
    return
end
