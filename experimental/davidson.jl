# Included inside PartialTEEigen. Restarted block Davidson-style Rayleigh-Ritz
# iteration, entirely inside one CUDA block. Intended for low TE modes, k<=11.
export DavidsonWorkspace, davidson!, davidson, check_davidson, reset_davidson!

struct DavidsonWorkspace{N,K,S,M}
    values::CuVector{Float32}
    vectors::CuMatrix{Float32} # complete vectors, required for residual checks
    residuals::CuVector{Float32}
    info::CuVector{Int32} # status (0 ok/1 limit/2 rank failure/3 Ritz failure), iterations, warm-used
    seed::CuMatrix{Float32} # all n x (k+2) Ritz vectors, not cropped output rows
    seed_valid::CuVector{Int32}
end

function DavidsonWorkspace(n::Integer,k::Integer)
    1 <= k <= 11 || throw(ArgumentError("Davidson prototype supports 1 <= k <= 11"))
    s = k+2
    m = 2s
    m <= n <= 81 || throw(ArgumentError("expected 2(k+2) <= n <= 81"))
    DavidsonWorkspace{Int(n),Int(k),s,m}(CUDA.zeros(Float32,k),CUDA.zeros(Float32,n,k),
        CUDA.zeros(Float32,k),CUDA.zeros(Int32,3),CUDA.zeros(Float32,n,s),CUDA.zeros(Int32,1))
end

@inline function warp_sum(x)
    for offset in (16,8,4,2,1)
        x += shfl_down_sync(UInt32(0xffffffff),x,offset)
    end
    return x
end

# Classical Gram-Schmidt with two passes. One warp per dot product; every
# block thread participates in barriers, including inactive matrix rows.
function orthonormalize!(B,dots,meta,n,cols,tid,nt)
    one = Int32(1)
    lane = (tid-one)%Int32(32)+one
    warp = (tid-one)÷Int32(32)+one
    warps = nt÷Int32(32)
    for col in one:cols
        valid = false
        for attempt in one:Int32(2)
            for pass in one:Int32(2)
                for j in warp:warps:col-one
                    value = 0f0
                    for row in lane:Int32(32):n
                        @inbounds value = muladd(B[row,j],B[row,col],value)
                    end
                    value = warp_sum(value)
                    if lane == one
                        @inbounds dots[j] = value
                    end
                end
                sync_threads()
                for row in tid:nt:n
                    @inbounds x = B[row,col]
                    for j in one:col-one
                        @inbounds x = muladd(-dots[j],B[row,j],x)
                    end
                    @inbounds B[row,col] = x
                end
                sync_threads()
            end
            if warp == one
                value = 0f0
                for row in lane:Int32(32):n
                    @inbounds value = muladd(B[row,col],B[row,col],value)
                end
                value = warp_sum(value)
                if lane == one
                    @inbounds meta[1] = sqrt(value)
                end
            end
            sync_threads()
            @inbounds scale = meta[1]
            valid = isfinite(scale) && scale > 1f-8
            if valid
                for row in tid:nt:n
                    @inbounds B[row,col] /= scale
                end
                sync_threads()
                break
            elseif attempt == one && isfinite(scale)
                # A dependent correction can occur for an already converged
                # oversampling vector; try a high-order coordinate complement.
                for row in tid:nt:n
                    @inbounds B[row,col] = Float32(row == n-col+one)
                end
                sync_threads()
            else
                return false
            end
        end
        valid || return false
    end
    return true
end

function davidson_kernel!(values,vectors,residuals,info,A,tol,maxiter,
                          ::Val{N},::Val{K},::Val{S},::Val{M},seed,seed_valid,
                          ::Val{WARM}) where {N,K,S,M,WARM}
    B = CuStaticSharedArray(Float32,(N,M))
    AB = CuStaticSharedArray(Float32,(N,M))
    X = CuStaticSharedArray(Float32,(N,S))
    residual = CuStaticSharedArray(Float32,(N,S))
    T = CuStaticSharedArray(Float32,(M,M))
    U = CuStaticSharedArray(Float32,(M,M))
    theta = CuStaticSharedArray(Float32,M)
    norms = CuStaticSharedArray(Float32,S)
    dots = CuStaticSharedArray(Float32,M)
    meta = CuStaticSharedArray(Float32,2)
    ritz_info = CuStaticSharedArray(Int32,2)
    tiles = CuStaticSharedArray(Int32,(2,S*(S-1)÷2))
    n,k,s,m,one = Int32(N),Int32(K),Int32(S),Int32(M),Int32(1)
    tid,nt = threadIdx().x,blockDim().x
    lane,warp = (tid-one)%Int32(32)+one,(tid-one)÷Int32(32)+one
    warps = nt÷Int32(32)
    @inbounds usewarm = WARM && seed_valid[1] != 0
    sync_threads()
    if tid == one
        @inbounds seed_valid[1] = 0 # every failure invalidates the previous seed
        @inbounds info[3] = Int32(usewarm)
    end
    for idx in tid:nt:s*(s-one)÷Int32(2)
        # Bounded positive Float32 expression: truncation is floor here.
        cp = unsafe_trunc(Int32,(1f0+sqrt(1f0+8f0*Float32(idx-one)))*.5f0)+one
        rp = idx-(cp-one)*(cp-Int32(2))÷Int32(2)
        @inbounds tiles[1,idx],tiles[2,idx] = rp,cp
    end
    for row in tid:nt:n
        @inbounds d = A[row,row]
        rank = one
        bound = 0f0
        for j in one:n
            @inbounds other = A[j,j]
            rank += other < d || (other == d && j < row)
            @inbounds bound += abs(A[row,j])
        end
        @inbounds AB[row,1] = bound
        for col in one:s
            # Coordinate start biased toward the lowest diagonal, plus a small
            # dense seed. This is a TE heuristic, not a lowest-spectrum proof.
            perturbation = Float32(mod(row*Int32(13)+col*Int32(17),Int32(23))-Int32(11))*1f-4
            fresh = Float32(rank == col)+perturbation
            if usewarm
                @inbounds B[row,col] = seed[row,col]
                # Fresh exploration directions keep the initial space from
                # being restricted to previously converged (possibly wrong) modes.
                @inbounds B[row,s+col] = fresh
            else
                @inbounds B[row,col] = fresh
            end
        end
    end
    sync_threads()
    if tid == one
        bound = 0f0
        for row in one:n
            @inbounds bound = max(bound,AB[row,1])
        end
        @inbounds meta[2] = bound+1f0
    end
    sync_threads()
    cols = usewarm ? m : s
    for iteration in one:maxiter
        # Reorthogonalize retained Ritz vectors too: omitting this lets Float32
        # orthogonality drift accumulate and can prevent residual convergence.
        valid = orthonormalize!(B,dots,meta,n,cols,tid,nt)
        if !valid
            if tid == one
                @inbounds info[1],info[2] = Int32(2),iteration
            end
            return
        end
        for idx in tid:nt:n*cols
            row,col = (idx-one)%n+one,(idx-one)÷n+one
            value = 0f0
            for j in one:n
                @inbounds value = muladd(A[row,j],B[j,col],value)
            end
            @inbounds AB[row,col] = value
        end
        sync_threads()
        for idx in tid:nt:m*m
            row,col = (idx-one)%m+one,(idx-one)÷m+one
            if row <= col
                value = 0f0
                if row <= cols && col <= cols
                    for j in one:n
                        @inbounds value = muladd(B[j,row],AB[j,col],value)
                    end
                elseif row == col
                    @inbounds value = meta[2]
                end
                @inbounds T[row,col],T[col,row] = value,value
            end
        end
        sync_threads()
        # GPU-only Rayleigh-Ritz eigensolve. Its internal shared storage is
        # separate from B/AB/X; no host eigensolve or per-iteration host polling.
        SmallTEEigen.jacobi_kernel!(theta,U,ritz_info,T,one,1f-7,Int32(30),Val(M),Val(M),tiles,Val(true))
        sync_threads()
        @inbounds ritz_failed = ritz_info[1] != 0
        if ritz_failed
            if tid == one
                @inbounds info[1],info[2] = Int32(3),iteration
            end
            return
        end
        for idx in tid:nt:n*s
            row,col = (idx-one)%n+one,(idx-one)÷n+one
            value = 0f0
            for j in one:cols
                @inbounds value = muladd(B[row,j],U[j,col],value)
            end
            @inbounds X[row,col] = value
        end
        sync_threads()
        # Reuse A*B to form full-space Ritz residuals. An explicit A*X check
        # below verifies candidate convergence independently of this reuse.
        for idx in tid:nt:n*s
            row,col = (idx-one)%n+one,(idx-one)÷n+one
            value = 0f0
            for j in one:cols
                @inbounds value = muladd(AB[row,j],U[j,col],value)
            end
            @inbounds residual[row,col] = value-X[row,col]*theta[col]
        end
        sync_threads()
        for col in warp:warps:s
            value = 0f0
            for row in lane:Int32(32):n
                @inbounds value = muladd(residual[row,col],residual[row,col],value)
            end
            value = warp_sum(value)
            if lane == one
                @inbounds norms[col] = sqrt(value)
            end
        end
        sync_threads()
        done = true
        for col in one:k
            @inbounds nr = norms[col]
            done &= isfinite(nr) && nr <= tol
        end
        if done || iteration == maxiter
            for idx in tid:nt:n*s
                row,col = (idx-one)%n+one,(idx-one)÷n+one
                value = 0f0
                for j in one:n
                    @inbounds value = muladd(A[row,j],X[j,col],value)
                end
                @inbounds residual[row,col] = value-X[row,col]*theta[col]
            end
            sync_threads()
            for col in warp:warps:s
                value = 0f0
                for row in lane:Int32(32):n
                    @inbounds value = muladd(residual[row,col],residual[row,col],value)
                end
                value = warp_sum(value)
                if lane == one
                    @inbounds norms[col] = sqrt(value)
                end
            end
            sync_threads()
            done = true
            for col in one:k
                @inbounds nr = norms[col]
                done &= isfinite(nr) && nr <= tol
            end
        end
        if done || iteration == maxiter
            for idx in tid:nt:n*k
                @inbounds vectors[idx] = X[idx]
            end
            for col in tid:nt:k
                @inbounds values[col],residuals[col] = theta[col],norms[col]
            end
            if done
                for idx in tid:nt:n*s
                    @inbounds seed[idx] = X[idx]
                end
            end
            if tid == one
                @inbounds info[1],info[2] = done ? Int32(0) : Int32(1),iteration
                @inbounds seed_valid[1] = Int32(done)
            end
            return
        end
        for idx in tid:nt:n*s
            row,col = (idx-one)%n+one,(idx-one)÷n+one
            @inbounds B[row,col] = X[row,col]
            @inbounds denom = max(abs(A[row,row]-theta[col]),.25f0)
            @inbounds B[row,s+col] = -residual[row,col]/denom
        end
        sync_threads()
        cols = m
    end
    return
end

function davidson!(ws::DavidsonWorkspace{N,K,S,M},A::CuMatrix{Float32};tol=2f-5,maxiter=40,
                   warm_start=false) where {N,K,S,M}
    size(A) == (N,N) || throw(DimensionMismatch("workspace and input differ"))
    isfinite(tol) && tol > 0 || throw(ArgumentError("tol must be finite and positive"))
    1 <= maxiter <= typemax(Int32) || throw(ArgumentError("invalid iteration limit"))
    @cuda threads=256 blocks=1 davidson_kernel!(ws.values,ws.vectors,ws.residuals,ws.info,A,
        Float32(tol),Int32(maxiter),Val(N),Val(K),Val(S),Val(M),ws.seed,ws.seed_valid,Val(warm_start))
    return ws.values,ws.vectors
end

"Invalidate a scan's history. Do this before each independently timed scan."
reset_davidson!(ws::DavidsonWorkspace) = (fill!(ws.seed_valid,Int32(0));ws)

function check_davidson(ws::DavidsonWorkspace)
    info = Array(ws.info)
    info[1] == 0 || error("Davidson failed: status=$(info[1]), iterations=$(info[2])")
    return info[2]
end

function davidson(A::CuMatrix{Float32},k::Integer,rows::UnitRange;kwargs...)
    1 <= first(rows) <= last(rows) <= size(A,1) || throw(ArgumentError("invalid rows"))
    ws = DavidsonWorkspace(size(A,1),k)
    davidson!(ws,A;kwargs...)
    check_davidson(ws)
    return ws.values,ws.vectors[rows,:]
end
