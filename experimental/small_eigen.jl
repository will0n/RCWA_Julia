module SmallTEEigen

using CUDA

export JacobiWorkspace, jacobi!, jacobi, check_convergence

"""
Preallocated experimental real symmetric eigensolver, n <= 81.
Accumulates only `rows` of the eigenvector matrix, returning the smallest k
algebraic eigenvalues. The entire original matrix is diagonalized.
Input must be finite, symmetric Float32; both triangles are read.
"""
struct JacobiWorkspace{N,R}
    values::CuVector{Float32}
    vectors::CuMatrix{Float32}
    info::CuVector{Int32} # 0 = converged, 1 = iteration limit, 2 = nonfinite input; then sweeps
    firstrow::Int32
    threads::Int
    tiles::CuMatrix{Int32}
    compact::Bool
end

function jacobi_tiles(n::Integer,k::Integer,rows::UnitRange;threads=256,compact=false)
    1 <= n <= 81 || throw(ArgumentError("experimental solver supports 1 <= n <= 81"))
    1 <= k <= n || throw(ArgumentError("expected 1 <= k <= n"))
    1 <= first(rows) <= last(rows) <= n || throw(ArgumentError("invalid eigenvector rows"))
    # Keep static shared storage within 48 KiB, including rotation work arrays.
    4*(n*n + n*length(rows) + 5*(n+1)) <= 48*1024 ||
        throw(ArgumentError("too many rows for shared memory; validate in row chunks"))
    threads in (128,256) || throw(ArgumentError("threads must be 128 or 256"))
    npairs = (isodd(n) ? n+1 : n)÷2
    tiles = Matrix{Int32}(undef,2,compact ? npairs*(npairs-1)÷2 : 0)
    index = 0
    if compact
        for cp in 2:npairs, rp in 1:cp-1
            index += 1
            tiles[:,index] .= (rp,cp)
        end
    end
    return tiles
end

function JacobiWorkspace(n::Integer, k::Integer, rows::UnitRange; threads=256, compact=false)
    tiles = jacobi_tiles(n,k,rows;threads=threads,compact=compact)
    JacobiWorkspace{Int(n),length(rows)}(CUDA.zeros(Float32,k),
        CUDA.zeros(Float32,length(rows),k), CUDA.zeros(Int32,2), Int32(first(rows)),threads,
        CuArray(tiles),compact)
end

# Round-robin matching: a fixed dummy vertex for odd n; every unordered pair
# appears once per sweep. Entries beyond n rotate by identity.
@inline function pair_indices(pair, round, ring)
    one = Int32(1)
    p = pair == 0 ? ring+one : mod(round+pair,ring)+one
    q = mod(round-pair+ring,ring)+one
    return p,q
end

function jacobi_kernel!(values, vectors, info, input, firstrow, tol, max_sweeps,
                        ::Val{N}, ::Val{R}, tiles=nothing, ::Val{COMPACT}=Val(false),
                        transform=nothing) where {N,R,COMPACT}
    A = CuStaticSharedArray(Float32,(N,N))
    V = CuStaticSharedArray(Float32,(R,N))
    # c, s and updated diagonal for each pair
    cs = CuStaticSharedArray(Float32,(3,N+1))
    pairs = CuStaticSharedArray(Int32,(2,N+1))
    tid, nt = threadIdx().x, blockDim().x
    n,r,one = Int32(N),Int32(R),Int32(1)
    padded = isodd(N) ? n+one : n
    npairs, ring = padded÷Int32(2), padded-one
    finite_input = true
    for idx in tid:nt:n*n
        @inbounds value = input[idx]
        finite_input &= isfinite(value)
        @inbounds A[idx] = value
    end
    # A NaN off-diagonal would otherwise bypass abs(b)>tol and be zeroed by
    # a later tile update, falsely appearing to converge. Check every element.
    if sync_threads_and(finite_input) == 0
        if tid == one
            @inbounds info[1],info[2] = Int32(2),Int32(0)
        end
        return
    end
    for idx in tid:nt:r*n
        row, col = (idx-one)%r+one,(idx-one)÷r+one
        @inbounds if transform === nothing
            V[idx] = Float32(row+firstrow-one == col)
        else
            V[idx] = transform[row+firstrow-one,col]
        end
    end
    sync_threads()
    converged = false
    sweeps = Int32(0)
    for sweep in one:max_sweeps
        for round in Int32(0):ring-one
            if tid <= npairs
                p,q = pair_indices(tid-one,round,ring)
                @inbounds pairs[1,tid],pairs[2,tid] = p,q
                c,s = 1f0,0f0
                if p <= N && q <= N
                    @inbounds a,b,d = A[p,p],A[p,q],A[q,q]
                    if abs(b) > tol
                        tau = (d-a)/(2f0*b)
                        t = abs(tau) > 1f10 ? .5f0/tau :
                            copysign(1f0,tau)/(abs(tau)+sqrt(1f0+tau*tau))
                        c = inv(sqrt(1f0+t*t))
                        s = t*c
                        a -= t*b
                        d += t*b
                    end
                    @inbounds cs[3,p],cs[3,q] = a,d
                end
                @inbounds cs[1,tid],cs[2,tid] = c,s
            end
            sync_threads()
            # Each off-diagonal 2x2 tile reads/writes only its own elements.
            # Fuse G_row' * tile * G_col, then mirror its transpose exactly.
            # This halves tile arithmetic and needs no intermediate barrier.
            count = COMPACT ? npairs*(npairs-one)÷Int32(2) : npairs*npairs
            for idx in tid:nt:count
                if COMPACT
                    @inbounds rp,cp = tiles[1,idx],tiles[2,idx]
                else
                    rp,cp = (idx-one)%npairs+one,(idx-one)÷npairs+one
                end
                if COMPACT || rp < cp
                    @inbounds p,q = pairs[1,rp],pairs[2,rp]
                    @inbounds u,v = pairs[1,cp],pairs[2,cp]
                    @inbounds cr,sr = cs[1,rp],cs[2,rp]
                    @inbounds cc,sc = cs[1,cp],cs[2,cp]
                    if sr != 0f0 || sc != 0f0
                        @inbounds a = p <= N && u <= N ? A[p,u] : 0f0
                        @inbounds b = p <= N ? A[p,v] : 0f0
                        @inbounds c = u <= N ? A[q,u] : 0f0
                        @inbounds d = A[q,v]
                        x,y = cr*a-sr*c,cr*b-sr*d
                        z,w = sr*a+cr*c,sr*b+cr*d
                        a,b,c,d = x*cc-y*sc,x*sc+y*cc,z*cc-w*sc,z*sc+w*cc
                        if p <= N && u <= N
                            @inbounds A[p,u],A[u,p] = a,a
                        end
                        if p <= N
                            @inbounds A[p,v],A[v,p] = b,b
                        end
                        if u <= N
                            @inbounds A[q,u],A[u,q] = c,c
                        end
                        @inbounds A[q,v],A[v,q] = d,d
                    end
                end
            end
            # Only the requested rows of V are accumulated.
            for idx in tid:nt:r*npairs
                row,pair = (idx-one)%r+one,(idx-one)÷r+one
                @inbounds p,q = pairs[1,pair],pairs[2,pair]
                if p <= N && q <= N
                    @inbounds c,s = cs[1,pair],cs[2,pair]
                    if s != 0f0
                        @inbounds x,y = V[row,p],V[row,q]
                        @inbounds V[row,p],V[row,q] = c*x-s*y,s*x+c*y
                    end
                end
            end
            if tid <= npairs
                @inbounds p,q = pairs[1,tid],pairs[2,tid]
                if p <= N && q <= N
                    @inbounds A[p,p],A[q,q] = cs[3,p],cs[3,q]
                    @inbounds A[p,q],A[q,p] = 0f0,0f0
                end
            end
            sync_threads()
        end
        bad = false
        for idx in tid:nt:n*n
            row,col = (idx-one)%n+one,(idx-one)÷n+one
            @inbounds x = A[idx]
            bad |= !isfinite(x) || (row != col && abs(x) > tol)
        end
        sweeps = Int32(sweep)
        converged = sync_threads_or(bad) == 0
        converged && break
    end
    if tid == 1
        @inbounds info[1],info[2] = converged ? Int32(0) : Int32(1),sweeps
    end
    # Deterministic rank selection (including exact eigenvalue ties).
    for col in tid:nt:n
        @inbounds d = A[col,col]
        rank = one
        for j in one:n
            @inbounds other = A[j,j]
            rank += (other < d || (other == d && j < col))
        end
        if rank <= length(values)
            @inbounds values[rank] = d
            for row in one:r
                @inbounds vectors[row,rank] = V[row,col]
            end
        end
    end
    return
end

"Launch asynchronously; callers must check `info` before using unconverged results."
function jacobi!(ws::JacobiWorkspace{N,R}, A::CuMatrix{Float32};
                 tol=1f-7, max_sweeps=30) where {N,R}
    size(A) == (N,N) || throw(DimensionMismatch("workspace and input differ"))
    isfinite(tol) && tol > 0 || throw(ArgumentError("tol must be finite and positive"))
    max_sweeps > 0 || throw(ArgumentError("max_sweeps must be positive"))
    @cuda threads=ws.threads blocks=1 jacobi_kernel!(ws.values,ws.vectors,ws.info,A,
        ws.firstrow,Float32(tol),Int32(max_sweeps),Val(N),Val(R),ws.tiles,Val(ws.compact))
    return ws.values,ws.vectors
end

function check_convergence(ws::JacobiWorkspace)
    info = Array(ws.info)
    info[1] == 0 || error("small CUDA Jacobi failed to converge after $(info[2]) sweeps")
    return Int(info[2])
end

"Allocating, checked interface, with device-resident outputs."
function jacobi(A::CuMatrix{Float32}, k::Integer, rows::UnitRange; compact=false, kwargs...)
    ws = JacobiWorkspace(size(A,1),k,rows;compact=compact)
    jacobi!(ws,A;kwargs...)
    check_convergence(ws)
    return ws.values,ws.vectors
end

include("batched_jacobi.jl")
include("ipt_kernel.jl")
include("ipt.jl")

end
