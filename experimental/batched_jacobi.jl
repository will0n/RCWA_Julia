# Included inside SmallTEEigen. Each block owns one independent matrix.
export BatchJacobiWorkspace, jacobi_batch!, jacobi_batch, check_batch_convergence,
       jacobi_transformed_batch

struct BatchJacobiWorkspace{N,R}
    values::CuMatrix{Float32}       # k x batch
    vectors::CuArray{Float32,3}     # requested rows x k x batch
    info::CuMatrix{Int32}           # status/sweeps x batch
    tiles::CuMatrix{Int32}
    firstrow::Int32
    threads::Int
end

function BatchJacobiWorkspace(n::Integer,k::Integer,rows::UnitRange,batch::Integer;threads=256)
    batch >= 1 || throw(ArgumentError("batch must be positive"))
    tiles = jacobi_tiles(n,k,rows;threads=threads,compact=true)
    BatchJacobiWorkspace{Int(n),length(rows)}(CUDA.zeros(Float32,k,batch),
        CUDA.zeros(Float32,length(rows),k,batch),CUDA.zeros(Int32,2,batch),
        CuArray(tiles),Int32(first(rows)),threads)
end

function jacobi_batch_kernel!(values,vectors,info,A,firstrow,tol,max_sweeps,
                              ::Val{N},::Val{R},tiles,transform=nothing) where {N,R}
    point = blockIdx().x
    jacobi_kernel!(view(values,:,point),view(vectors,:,:,point),view(info,:,point),
        view(A,:,:,point),firstrow,tol,max_sweeps,Val(N),Val(R),tiles,Val(true),transform)
    return
end

"Launch one block per matrix; check all statuses before trusting the batch."
function jacobi_batch!(ws::BatchJacobiWorkspace{N,R},A::CuArray{Float32,3};
                       tol=1f-7,max_sweeps=30,transform=nothing) where {N,R}
    size(A) == (N,N,size(ws.values,2)) || throw(DimensionMismatch("workspace and batch differ"))
    _check_jacobi_transform(transform,N)
    isfinite(tol) && tol > 0 || throw(ArgumentError("tol must be finite and positive"))
    1 <= max_sweeps <= typemax(Int32) || throw(ArgumentError("invalid sweep limit"))
    @cuda threads=ws.threads blocks=size(A,3) jacobi_batch_kernel!(ws.values,ws.vectors,
        ws.info,A,ws.firstrow,Float32(tol),Int32(max_sweeps),Val(N),Val(R),ws.tiles,transform)
    return ws.values,ws.vectors
end

function _check_jacobi_transform(transform,n)
    isnothing(transform) && return nothing
    transform isa CuMatrix{Float32} ||
        throw(ArgumentError("transform must be a GPU Float32 matrix"))
    size(transform) == (n,n) || throw(DimensionMismatch("transform must be n by n"))
    return nothing
end

function check_batch_convergence(ws::BatchJacobiWorkspace)
    info = Array(ws.info)
    failed = findall(!=(0),view(info,1,:))
    isempty(failed) || error("batched Jacobi failed at point indices $failed")
    return vec(info[2,:])
end

function jacobi_batch(A::CuArray{Float32,3},k::Integer,rows::UnitRange;kwargs...)
    ws = BatchJacobiWorkspace(size(A,1),k,rows,size(A,3))
    jacobi_batch!(ws,A;kwargs...)
    check_batch_convergence(ws)
    return ws.values,ws.vectors
end

"""
    jacobi_transformed_batch(A, k, rows, S; tol=1f-7, max_sweeps=30)

Return the lowest k eigenvalues and rows of S*U for each symmetric matrix
in A. S is one shared GPU Float32 n-by-n matrix. Large row ranges are
processed in chunks to respect the static shared-memory limit. Each chunk
repeats the eigensolve and checks convergence for the whole batch.
"""
function jacobi_transformed_batch(A::CuArray{Float32,3},k::Integer,
                                  rows::UnitRange,S;tol=1f-7,max_sweeps=30)
    n, m, batch = size(A)
    n == m || throw(DimensionMismatch("expected square matrices"))
    1 <= n <= 81 || throw(ArgumentError("experimental solver supports 1 <= n <= 81"))
    1 <= k <= n || throw(ArgumentError("expected 1 <= k <= n"))
    1 <= first(rows) <= last(rows) <= n || throw(ArgumentError("invalid eigenvector rows"))
    batch >= 1 || throw(ArgumentError("batch must be positive"))
    S === nothing && throw(ArgumentError("S must be a GPU Float32 matrix"))
    _check_jacobi_transform(S,n)
    maxrows = (48*1024÷4 - n*n - 5*(n+1))÷n
    maxrows >= 1 || throw(ArgumentError("no rows fit in shared memory"))
    if length(rows) <= maxrows
        return jacobi_batch(A,k,rows;transform=S,tol,max_sweeps)
    end
    values = CuMatrix{Float32}(undef,k,batch)
    vectors = CuArray{Float32}(undef,length(rows),k,batch)
    for offset in 0:maxrows:length(rows)-1
        count = min(maxrows,length(rows)-offset)
        chunk = (first(rows)+offset):(first(rows)+offset+count-1)
        ws = BatchJacobiWorkspace(n,k,chunk,batch)
        jacobi_batch!(ws,A;tol,max_sweeps,transform=S)
        check_batch_convergence(ws)
        if offset == 0
            copyto!(values,ws.values)
        end
        copyto!(view(vectors,offset+1:offset+count,:,:),ws.vectors)
    end
    return values,vectors
end
