# The same compact round-robin Jacobi sweeps and checked IPT iteration as CUDA.
# Metal threadgroups have 32 KiB of shared storage. Split Jacobi's retained
# rows as needed and spill only IPT's rotated matrix for large problems.
module MetalEigen
using Metal

const _shared = MtlThreadGroupArray
@inline _lane() = Int32(thread_position_in_threadgroup_1d())
@inline _width() = Int32(threads_per_threadgroup_1d())
@inline _point() = Int32(threadgroup_position_in_grid_1d())
@inline _barrier() = threadgroup_barrier(Metal.MemoryFlagThreadGroup)
@inline _matrix_barrier(::Nothing) = _barrier()
@inline _matrix_barrier(scratch) = threadgroup_barrier(Metal.MemoryFlagDevice)

const THREADS = 128
@inline function _any_lane(bad)
    flags = MtlThreadGroupArray(Int32,THREADS)
    t = _lane()
    @inbounds flags[t] = Int32(bad)
    _barrier()
    if t == 1
        result = Int32(0)
        @inbounds for i in 1:THREADS
            result |= flags[i]
        end
        @inbounds flags[1] = result
    end
    _barrier()
    @inbounds result = flags[1] != 0
    _barrier()
    return result
end

include("../common/jacobi_kernel.jl")
include("../common/ipt_kernel.jl")

function _jacobi_batch!(values,vectors,status,A,tiles,transform,firstrow,offset,
                        ::Val{N},::Val{R}) where {N,R}
    b = _point()
    @inbounds code = status[b]
    (code == 1 || code >= 4) || return
    info = _shared(Int32,2)
    @inbounds jacobi_kernel!(view(values,:,b),view(vectors,offset+1:offset+R,:,b),
        info,view(A,:,:,b),firstrow+offset,1f-7,Int32(30),Val(N),Val(R),tiles,Val(true),transform)
    _barrier()
    if _lane() == 1
        @inbounds if info[1] != 0
            status[b] = info[1] == 2 ? Int32(2) : Int32(3)
        end
    end
    return
end

# A single large matrix otherwise serializes every row tile. Each group
# repeats the same rotations, owns distinct output rows and writes a private
# spectrum/status. Never race a fallback against the original IPT status.
function _jacobi_rows!(values,vectors,status,A,tiles,transform,spectra,::Val{N},::Val{R}) where {N,R}
    g = Int(_point())
    @inbounds code = status[1]
    (code == 1 || code >= 4) || return
    offset = (g-1)*R
    info = _shared(Int32,2)
    @inbounds jacobi_kernel!(view(spectra,:,g),view(vectors,offset+1:offset+R,:,1),
        info,view(A,:,:,1),Int32(1+offset),1f-7,Int32(30),Val(N),Val(R),tiles,Val(true),transform)
    _barrier()
    threadgroup_barrier(Metal.MemoryFlagDevice)
    if g == 1
        @inbounds for i in _lane():_width():length(values)
            values[i]=spectra[i,1]
        end
    end
    if _lane()==1
        @inbounds status[g+1]=info[1]
    end
    return
end

function _metal_eigen(A,k,rows;ipt=false,transform=nothing,maxiter=12,return_status=false,
                      adaptive=false,return_stats=false,parallel_rows=false)
    n,m,batch = size(A)
    n == m && 1 <= k <= n <= 81 && batch > 0 ||
        throw(ArgumentError("expected a square matrix size up to 81"))
    0 <= maxiter <= typemax(Int32) || throw(ArgumentError("invalid iteration count"))
    1 <= first(rows) <= last(rows) <= n || throw(ArgumentError("invalid rows"))
    isnothing(transform) || size(transform) == (n,n) || throw(DimensionMismatch("invalid transform"))
    capacity = (8192 - n*n - 5*(n+1) - 2THREADS - 64)÷n
    chunk = cld(length(rows),cld(length(rows),capacity))
    split = parallel_rows && batch==1 && length(rows)==n && chunk<n
    if split
        # Prefer a single launch (e.g. nine groups of nine rows at M=81).
        divisor = findlast(r->n%r==0,1:capacity)
        divisor*2 >= capacity && (chunk=divisor)
    end
    groups = split ? n÷chunk : 0
    values = MtlArray{Float32}(undef,k,batch)
    vectors = MtlArray{Float32}(undef,length(rows),k,batch)
    status = MtlArray(groups==0 ? ones(Int32,batch) : [Int32(1); zeros(Int32,groups)])
    if ipt
        isodd(n) && n >= 5 && k <= 19 && isnothing(transform) ||
            throw(ArgumentError("TE IPT requires 2 <= N <= 40 and Nc <= 9"))
        candidates = min(n,max(k,7))
        block = !adaptive || n<=7 || candidates==n ? 0 : min(n-1,candidates+5,20)
        candidates += Int(block!=0)
        # Budget the nested Jacobi buffers, rotation and lane reductions
        # as well as X, Z and the Gram matrix. Only B may spill to device.
        words = n*n + 2n*candidates + candidates^2 + 2n + 5candidates + 50
        extra = 3block^2 + 5*(block+1) + 10THREADS + 64
        scratch = words+extra <= 8192 ? nothing : similar(A)
        @metal threads=THREADS groups=batch ipt_kernel!(
            values,vectors,status,A,Int32(first(rows)),Int32(maxiter),Val(n),Val(candidates),
            scratch,Val(block),Val(return_stats))
    end
    npairs = (n+1)÷2
    tiles = Matrix{Int32}(undef,2,max(1,npairs*(npairs-1)÷2))
    z = 0
    for col in 2:npairs, row in 1:col-1
        z += 1
        tiles[1,z],tiles[2,z] = row,col
    end
    device_tiles = MtlArray(tiles)
    if groups > 0
        spectra = MtlArray{Float32}(undef,k,groups)
        @metal threads=THREADS groups=groups _jacobi_rows!(
            values,vectors,status,A,device_tiles,transform,spectra,Val(n),Val(chunk))
    end
    for offset in groups*chunk:chunk:length(rows)-1
        count = min(chunk,length(rows)-offset)
        @metal threads=THREADS groups=batch _jacobi_batch!(
            values,vectors,status,A,device_tiles,transform,Int32(first(rows)),Int32(offset),Val(n),Val(count))
    end
    flags = Array(status)
    if groups > 0
        all(iszero,view(flags,2:length(flags))) || error("Metal Jacobi row block failed")
        resize!(flags,1)
    end
    labels = (:accepted,:legacy_rejection,:invalid,:failed,:preconditioner,:nonfinite,
              :residual,:separation,:orthogonality,:spectral_bound,:zero_denominator)
    reasons = return_stats ? Symbol[] : nothing
    for (b,code) in pairs(flags)
        code == 2 && error("nonfinite eigenproblem at point $b")
        code == 3 && error("Metal Jacobi failed to converge at point $b")
        return_stats && push!(reasons,code==1 && maxiter==0 ? :disabled : labels[code+1])
        flags[b] = Int32(code!=0)
    end
    result = return_status ? (values,vectors,flags) : (values,vectors)
    return_stats || return result
    counts=Dict(key=>count(==(key),reasons) for key in unique(reasons))
    (result...,(;reasons,counts))
end
end

using .MetalEigen: _metal_eigen
