export ipt, ipt_batch
const _IPT_REASONS = (:accepted,:legacy_rejection,:invalid,:failed,:preconditioner,
                      :nonfinite,:residual,:separation,:orthogonality,:spectral_bound,:zero_denominator)

# Block-uniform gate on the device. Accepted matrices never enter Jacobi.
# Reuse the existing Jacobi implementation with the original (unrotated) A.
function ipt_fallback_kernel!(values, vectors, status, A, firstrow, offset,
                              ::Val{N}, ::Val{R}) where {N,R}
    point = blockIdx().x
    @inbounds code = status[point]
    (code == 1 || code >= 4) || return
    info = CuStaticSharedArray(Int32, 2)
    rows = (offset+1):(offset+R)
    @inbounds jacobi_kernel!(view(values,:,point), view(vectors,rows,:,point),
                             info, view(A,:,:,point), firstrow+offset,
                             1f-7, Int32(30), Val(N), Val(R))
    sync_threads()
    if threadIdx().x == 1
        @inbounds if info[1] != 0
            status[point] = info[1] == 2 ? Int32(2) : Int32(3)
        end
    end
    return
end

"""
    ipt_batch(A, k, rows; maxiter=12, return_status=false, return_stats=false, adaptive=true)

Solve a batch of real symmetric Float32 TE matrices on the GPU. Each block
rotates an adaptive central block, then applies `maxiter` adaptive IPT
updates to the full-length vectors. Unsafe or unconverged points are solved
again with GPU Jacobi. With `return_status=true`, the third result is a host
vector (0 = accepted IPT, 1 = Jacobi). A failed fallback always throws.
`return_stats=true` appends a named tuple with per-point `reasons` and
aggregate `counts`. Use `adaptive=false` to diagnose the original 5×5 rotation.
"""
function ipt_batch(A::CuArray{Float32,3}, k::Integer, rows::UnitRange;
                   maxiter::Integer=12, return_status::Bool=false, return_stats::Bool=false,
                   adaptive::Bool=true)
    n, m, batch = size(A)
    n == m && 5 <= n <= 81 && isodd(n) && batch > 0 ||
        throw(ArgumentError("expected a nonempty batch of odd square matrices of order 5:2:81"))
    isodd(k) && 1 <= k <= min(19,n) || throw(ArgumentError("expected odd k in 1:min(19,n)"))
    1 <= first(rows) <= last(rows) <= n || throw(ArgumentError("invalid eigenvector rows"))
    0 <= maxiter <= typemax(Int32) || throw(ArgumentError("invalid iteration count"))

    r = length(rows)
    values = CuArray{Float32}(undef, k, batch)
    vectors = CuArray{Float32}(undef, r, k, batch)
    status = CuArray{Int32}(undef, batch)
    # A few extra columns separate the requested low modes from the
    # strongly coupled central harmonics in the interlacing check.
    candidates = min(n,max(Int(k),7))
    # Even capacity includes the partner at first-order Littrow. Keep the
    # largest case within 48 KiB of static shared memory on the GPU.
    block = !adaptive || n <= 7 || candidates == n ? 0 : min(n-1,candidates+5,20)
    candidates += Int(block != 0)
    threads = clamp(n*candidates, 128, 1024)
    @cuda threads=threads blocks=batch maxregs=64 ipt_kernel!(
        values, vectors, status, A, Int32(first(rows)), Int32(maxiter), Val(n), Val(candidates), nothing, Val(block), Val(true))

    # Full vectors at n=81 exceed the static shared memory available to
    # Jacobi. Its row accumulators are independent, so split only when needed.
    capacity = (48*1024÷4 - n*n - 5*(n+1) - 2) ÷ n
    chunk = cld(r,cld(r,capacity))
    for offset in 0:chunk:r-1
        nr = min(chunk,r-offset)
        @cuda threads=256 blocks=batch ipt_fallback_kernel!(
            values, vectors, status, A, Int32(first(rows)), Int32(offset), Val(n), Val(nr))
    end
    flags = Array(status)
    reasons = return_stats ? Symbol[] : nothing
    for (point, flag) in pairs(flags)
        flag == 2 && error("nonfinite eigenproblem at point $point")
        flag == 3 && error("GPU Jacobi fallback did not converge at point $point")
        if return_stats
            push!(reasons,flag == 1 && maxiter == 0 ? :disabled : _IPT_REASONS[flag+1])
        end
        flags[point] = Int32(flag != 0)
    end
    result = return_status ? (values,vectors,flags) : (values,vectors)
    return_stats || return result
    counts = Dict(key=>count(==(key),reasons) for key in unique(reasons))
    return (result...,(;reasons,counts))
end

"Single-matrix version of `ipt_batch`, compatible with the fast_rcwa_TE callback."
function ipt(A::CuMatrix{Float32}, k::Integer, rows::UnitRange;
             maxiter::Integer=12, return_status::Bool=false, return_stats::Bool=false,
                   adaptive::Bool=true)
    result = ipt_batch(reshape(A,size(A)...,1),k,rows;maxiter,return_status,return_stats,adaptive)
    l,V = result
    pair = (vec(l), reshape(V,length(rows),k))
    return (pair...,result[3:end]...)
end
