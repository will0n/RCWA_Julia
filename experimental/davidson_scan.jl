# Included inside PartialTEEigen. Sequential parameter continuation on one stream.
export DavidsonScanWorkspace, davidson_scan!, check_davidson_scan

struct DavidsonScanWorkspace{N,K,S,M}
    solver::DavidsonWorkspace{N,K,S,M}
    values::CuMatrix{Float32}
    vectors::CuArray{Float32,3} # complete vectors for validation and downstream cropping
    residuals::CuMatrix{Float32}
    info::CuMatrix{Int32}      # status / iterations / used-warm
end

function DavidsonScanWorkspace(n::Integer,k::Integer,batch::Integer)
    batch >= 1 || throw(ArgumentError("batch must be positive"))
    solver = DavidsonWorkspace(n,k)
    DavidsonScanWorkspace(solver,CUDA.zeros(Float32,k,batch),CUDA.zeros(Float32,n,k,batch),
        CUDA.zeros(Float32,k,batch),CUDA.zeros(Int32,3,batch))
end

function davidson_scan_step_kernel!(values,vectors,residuals,info,A,seed,seed_valid,
                                    point,tol,maxiter,::Val{N},::Val{K},::Val{S},::Val{M},
                                    ::Val{WARM}) where {N,K,S,M,WARM}
    davidson_kernel!(view(values,:,point),view(vectors,:,:,point),view(residuals,:,point),
        view(info,:,point),view(A,:,:,point),tol,maxiter,Val(N),Val(K),Val(S),Val(M),
        seed,seed_valid,Val(WARM))
    return
end

"Reset history and enqueue an ordered scan; one final status transfer checks all points."
function davidson_scan!(ws::DavidsonScanWorkspace{N,K,S,M},A::CuArray{Float32,3};
                        warm=true,restart_interval=16,tol=2f-5,maxiter=40) where {N,K,S,M}
    size(A) == (N,N,size(ws.values,2)) || throw(DimensionMismatch("workspace and scan differ"))
    restart_interval >= 1 || throw(ArgumentError("restart_interval must be positive"))
    isfinite(tol) && tol > 0 || throw(ArgumentError("tol must be finite and positive"))
    1 <= maxiter <= typemax(Int32) || throw(ArgumentError("invalid iteration limit"))
    reset_davidson!(ws.solver)
    for point in 1:size(A,3)
        usewarm = warm && (point-1)%restart_interval != 0
        @cuda threads=256 blocks=1 davidson_scan_step_kernel!(ws.values,ws.vectors,ws.residuals,
            ws.info,A,ws.solver.seed,ws.solver.seed_valid,Int32(point),Float32(tol),Int32(maxiter),
            Val(N),Val(K),Val(S),Val(M),Val(usewarm))
    end
    return ws.values,ws.vectors
end

function check_davidson_scan(ws::DavidsonScanWorkspace)
    info = Array(ws.info)
    failed = findall(!=(0),view(info,1,:))
    isempty(failed) || error("Davidson scan failed at point indices $failed; failed seeds were invalidated")
    return info
end
