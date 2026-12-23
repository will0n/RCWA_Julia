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

# Device primitives used by the shared Jacobi and IPT kernels.
const _shared = CuStaticSharedArray
@inline _lane() = threadIdx().x
@inline _width() = blockDim().x
@inline _point() = blockIdx().x
@inline _any_lane(bad) = sync_threads_or(bad) != 0
@inline _barrier() = sync_threads()
@inline _matrix_barrier(scratch) = sync_threads()

include(joinpath(@__DIR__, "..", "common", "jacobi_kernel.jl"))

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
