# Complete physical columns are accumulated by the shared Jacobi kernel.
# Normalize in Fourier space. One threadgroup per column also produces q.
function _finish_modes!(q,V,vals,P)
    j=Int(threadgroup_position_in_grid_1d())
    i=Int(thread_position_in_threadgroup_1d())
    n=size(V,1)
    sums=MtlThreadGroupArray(Float32,128)
    @inbounds begin
        s=0f0
        if i<=n
            u=V[i,j]
            if isnothing(P)
                s=u*u
            else
                for r in 1:n
                    s=muladd(P[i,r],V[r,j],s)
                end
                s*=u
            end
        end
        sums[i]=s
        d=64
        while d>0
            threadgroup_barrier(Metal.MemoryFlagThreadGroup)
            i<=d && (sums[i]+=sums[i+d])
            d>>=1
        end
        threadgroup_barrier(Metal.MemoryFlagThreadGroup)
        i<=n && (V[i,j]/=sqrt(sums[1]))
        if i==1
            v=vals[j]
            q[j]=v<=0 ? ComplexF32(sqrt(-v),0) : ComplexF32(0,sqrt(v))
        end
    end
    return
end

function _standalone(a::NTuple{8,T},lo,hi,k,factor,solver;
                     adaptive::Bool=true,return_status::Bool=false,return_stats::Bool=false,
                     maxiter::Integer=12) where T
    n=hi-lo+1
    if solver in (:cpu,:auto)
        (return_status || return_stats) && throw(ArgumentError("IPT diagnostics require :ipt"))
        return _host_modes(a,lo,hi,k,factor,:cpu)
    end
    T===Float32 && n<=81 || throw(ArgumentError("GPU modes require Float32 and M ≤ 81"))
    ipt=solver===:ipt
    if ipt
        factor===:te && isodd(n) && n>=5 && k<=19 ||
            throw(ArgumentError("Metal IPT requires TE, odd M in 5:81 and k ≤ 19"))
        # Even requests need one more candidate for the paired rotation.
        kwork=min(n,k+iseven(k))
    else
        solver===:jacobi || throw(ArgumentError("unsupported Metal eigensolver $solver"))
        (return_status || return_stats) && throw(ArgumentError("IPT diagnostics require :ipt"))
        kwork=k
    end
    p,f,nr,ng,n1,_,w,theta=Float64.(a)
    if factor===:te
        H=HostModes._te_mode_operator(p,f,nr,ng,n1,w,theta,lo:hi)
        transform=metric=nothing
    else
        H,L,P,_,R=HostModes._tm_mode_operator(p,f,nr,ng,n1,w,theta,lo:hi,factor)
        S=factor===:li ? R' \ Matrix{Float64}(I,n,n) : L
        transform=MtlArray(Matrix{Float32}(S))
        metric=MtlArray(Float32.(P))
    end
    A=MtlArray(reshape(Float32.(Symmetric(H)),n,n,1))
    result=_metal_eigen(A,kwork,1:n;ipt,transform,adaptive,maxiter,return_status,return_stats,parallel_rows=true)
    vals,V=result
    U=reshape(V,n,kwork)
    q=MtlArray{ComplexF32}(undef,k)
    @metal threads=128 groups=k _finish_modes!(q,U,vals,metric)
    (q,k==kwork ? U : U[:,1:k],result[3:end]...)
end
