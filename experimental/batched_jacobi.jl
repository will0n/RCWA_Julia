# Included inside SmallTEEigen. Each block owns one independent matrix.
export BatchJacobiWorkspace, jacobi_batch!, jacobi_batch, check_batch_convergence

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
                              ::Val{N},::Val{R},tiles) where {N,R}
    point = blockIdx().x
    jacobi_kernel!(view(values,:,point),view(vectors,:,:,point),view(info,:,point),
        view(A,:,:,point),firstrow,tol,max_sweeps,Val(N),Val(R),tiles,Val(true))
    return
end

"Launch one block per matrix; check all statuses before trusting the batch."
function jacobi_batch!(ws::BatchJacobiWorkspace{N,R},A::CuArray{Float32,3};
                       tol=1f-7,max_sweeps=30) where {N,R}
    size(A) == (N,N,size(ws.values,2)) || throw(DimensionMismatch("workspace and batch differ"))
    isfinite(tol) && tol > 0 || throw(ArgumentError("tol must be finite and positive"))
    1 <= max_sweeps <= typemax(Int32) || throw(ArgumentError("invalid sweep limit"))
    @cuda threads=ws.threads blocks=size(A,3) jacobi_batch_kernel!(ws.values,ws.vectors,
        ws.info,A,ws.firstrow,Float32(tol),Int32(max_sweeps),Val(N),Val(R),ws.tiles)
    return ws.values,ws.vectors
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
