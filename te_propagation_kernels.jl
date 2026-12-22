# Shared TE/TM propagation. Columns are modes, the last dimension is the scan.
function te_factors_kernel!(q,x,y1,y2,nc,values,waves,angles,
                            p::Float32,d::Float32,n1::Float32,n2::Float32,
                            ::Val{TM}) where {TM}
    z = (Int(blockIdx().x)-1)*Int(blockDim().x)+Int(threadIdx().x)
    k = size(q,1)
    if z <= length(q)
        i = (z-1)%k+1
        point = (z-1)÷k+1
        @inbounds begin
            lam, theta = waves[point], angles[point]
            order = i-(k+1)÷2
            kx = muladd(-Float32(order),lam/p,n1*sin(theta))
            kx2 = kx*kx
            qi = sqrt(ComplexF32(values[i,point]))
            q[i,point] = qi
            x[i,point] = exp(-(2f0*Float32(pi)/lam)*d*qi)
            a1 = sqrt_m(n1*n1-kx2)
            a2 = sqrt_m(n2*n2-kx2)
            y1[i,point] = TM ? a1/(n1*n1) : a1
            y2[i,point] = TM ? a2/(n2*n2) : a2
            if i == 1
                nc[point] = TM ? cos(theta)/n1 : n1*cos(theta)
            end
        end
    end
    return
end

function te_boundary_kernel!(AA,rhs,W,EW,q,x,y1,y2,nc)
    z = (Int(blockIdx().x)-1)*Int(blockDim().x)+Int(threadIdx().x)
    k = size(q,1)
    # One thread for each entry of a k x k block.
    if z <= k*k*size(q,2)
        i = (z-1)%k+1
        j = ((z-1)÷k)%k+1
        point = (z-1)÷(k*k)+1
        @inbounds begin
            w = ComplexF32(W[i,j,point])
            v = ComplexF32(EW[i,j,point])*q[j,point]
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

function te_efficiencies_kernel!(DR,DT,W,solution,x,y1,y2,nc,info)
    z = (Int(blockIdx().x)-1)*Int(blockDim().x)+Int(threadIdx().x)
    k = size(DR,1)
    if z <= length(DR)
        i = (z-1)%k+1
        point = (z-1)÷k+1
        @inbounds begin
            vt = zero(ComplexF32)
            vr = zero(ComplexF32)
            for j in 1:k
                a,b = solution[j,1,point],solution[j+k,1,point]
                xx = x[j,point]
                w = W[i,j,point]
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
