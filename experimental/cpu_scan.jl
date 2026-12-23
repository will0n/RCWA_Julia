module CPUScan

using LinearAlgebra

export cpu_scan, cpu_scan!

function validate_scan(A::Array{Float32,3}, k::Integer, rows::UnitRange,
                       workers::Integer)
    n, m, batch = size(A)
    n == m || throw(DimensionMismatch("each input matrix must be square"))
    n > 0 && batch > 0 || throw(ArgumentError("matrix and batch dimensions must be positive"))
    1 <= k <= n || throw(ArgumentError("expected 1 <= k <= matrix size"))
    eltype(rows) <: Integer || throw(ArgumentError("rows must contain integer indices"))
    !isempty(rows) && 1 <= first(rows) <= last(rows) <= n ||
        throw(ArgumentError("rows must be a nonempty range inside the matrix"))
    1 <= workers <= Threads.nthreads() ||
        throw(ArgumentError("workers must be between 1 and Threads.nthreads()=$(Threads.nthreads())"))
    return n, batch, min(Int(workers), batch)
end

function solve_chunk!(outvalues, outvectors, A, k, rows, firstpoint, lastpoint)
    # This buffer belongs to this task for its entire contiguous chunk. Julia
    # task migration therefore cannot make two tasks share a matrix buffer.
    buffer = Matrix{Float32}(undef, size(A,1), size(A,2))
    for point in firstpoint:lastpoint
        copyto!(buffer, view(A, :, :, point))
        H = Symmetric(buffer)
        factor = k == size(buffer,1) ? eigen!(H) : eigen!(H, 1:k)
        copyto!(view(outvalues, :, point), factor.values)
        copyto!(view(outvectors, :, :, point), view(factor.vectors, rows, :))
    end
    return nothing
end

"""
    cpu_scan!(outvalues, outvectors, A::Array{Float32,3}, k, rows; workers=1)

Compute the smallest `k` algebraic eigenpairs for every symmetric matrix in
`A[:,:,point]`, returning `(outvalues, outvectors)` with shapes `k × batch`
and `length(rows) × k × batch`. Only the requested eigenvector rows are copied
to the output. Input matrices are preserved; the upper triangle is used by
`Symmetric`, so callers must supply finite symmetric matrices.

Output storage is reused. Each call still allocates task objects, one input
matrix buffer per active task, and the allocations made by `eigen!` itself.
Each task processes a fixed contiguous chunk, reusing its own input buffer.
Output storage must not alias input storage or the other output array.

`workers` must be positive and at most `Threads.nthreads()`; no more than
`size(A,3)` tasks are needed. BLAS thread settings are never changed here.
For CPU batch benchmarks, set BLAS threads before timing, typically to one
when using several Julia workers. Concurrent calls must use distinct outputs.
"""
function cpu_scan!(outvalues::Matrix{Float32}, outvectors::Array{Float32,3},
                   A::Array{Float32,3}, k::Integer, rows::UnitRange;
                   workers::Integer=1)
    _, batch, active_workers = validate_scan(A, k, rows, workers)
    size(outvalues) == (k, batch) ||
        throw(DimensionMismatch("outvalues must have shape (k, batch)"))
    size(outvectors) == (length(rows), k, batch) ||
        throw(DimensionMismatch("outvectors must have shape (length(rows), k, batch)"))
    (Base.mightalias(outvalues, A) || Base.mightalias(outvectors, A) ||
     Base.mightalias(outvalues, outvectors)) &&
        throw(ArgumentError("output arrays must not alias input or each other"))
    if active_workers == 1
        solve_chunk!(outvalues, outvectors, A, k, rows, 1, batch)
    else
        @sync for worker in 1:active_workers
            firstpoint = fld((worker-1)*batch, active_workers)+1
            lastpoint = fld(worker*batch, active_workers)
            Threads.@spawn solve_chunk!(outvalues, outvectors, A, k, rows,
                                        firstpoint, lastpoint)
        end
    end
    return outvalues, outvectors
end

"""
    cpu_scan(A::Array{Float32,3}, k, rows; workers=1)

Allocate outputs and compute a CPU eigenpair batch. See [`cpu_scan!`](@ref)
for the input, threading, and output contracts.
"""
function cpu_scan(A::Array{Float32,3}, k::Integer, rows::UnitRange;
                  workers::Integer=1)
    _, batch, _ = validate_scan(A, k, rows, workers)
    values = Matrix{Float32}(undef, k, batch)
    vectors = Array{Float32,3}(undef, length(rows), k, batch)
    return cpu_scan!(values, vectors, A, k, rows; workers=workers)
end

end
