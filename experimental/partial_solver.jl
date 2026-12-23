module PartialTEEigen

using CUDA, LinearAlgebra
using ..SmallTEEigen
export SyevdxWorkspace, syevdx!, syevdx, check_syevdx

struct SyevdxWorkspace
    matrix::CuMatrix{Float32}
    values::CuVector{Float32}
    work::CuVector{Float32}
    info::CuVector{Int32}
    found::Base.RefValue{Cint}
    k::Int
end

function SyevdxWorkspace(n::Integer,k::Integer)
    1 <= k <= n || throw(ArgumentError("expected 1 <= k <= n"))
    S = CUDA.CUSOLVER
    A,W = CUDA.zeros(Float32,n,n),CUDA.zeros(Float32,n)
    found,count = Ref{Cint}(0),Ref{Cint}(0)
    S.cusolverDnSsyevdx_bufferSize(S.dense_handle(),'V',S.CUSOLVER_EIG_RANGE_I,
        'U',n,A,n,0f0,0f0,1,k,found,W,count)
    SyevdxWorkspace(A,W,CUDA.zeros(Float32,Int(count[])),CUDA.zeros(Int32,1),found,Int(k))
end

"Returns all n rows of the selected eigenvectors; input is preserved."
function syevdx!(ws::SyevdxWorkspace,A::CuMatrix{Float32})
    size(A) == size(ws.matrix) || throw(DimensionMismatch("workspace and input differ"))
    S = CUDA.CUSOLVER
    n = size(A,1)
    copyto!(ws.matrix,A)
    S.cusolverDnSsyevdx(S.dense_handle(),'V',S.CUSOLVER_EIG_RANGE_I,'U',n,
        ws.matrix,n,0f0,0f0,1,ws.k,ws.found,ws.values,ws.work,length(ws.work),ws.info)
    return view(ws.values,1:ws.k),view(ws.matrix,:,1:ws.k)
end

function check_syevdx(ws::SyevdxWorkspace)
    info = Array(ws.info)[1]
    info == 0 && ws.found[] == ws.k || error("cuSOLVER syevdx failed: info=$info, found=$(ws.found[])")
    return nothing
end

function syevdx(A::CuMatrix{Float32},k::Integer,rows::UnitRange)
    1 <= first(rows) <= last(rows) <= size(A,1) || throw(ArgumentError("invalid rows"))
    ws = SyevdxWorkspace(size(A,1),k)
    syevdx!(ws,A)
    check_syevdx(ws)
    return ws.values[1:k],ws.matrix[rows,1:k]
end

include("davidson.jl")
include("davidson_scan.jl")

end
