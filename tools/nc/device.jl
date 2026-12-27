# Device measurements use the same physical reference for all candidate plans.
function _nc_scatter!(R,T,r,t,idx)
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    if i<=length(r)
        p=(i-1)%length(idx)+1
        pos=idx[p]+((i-1)÷length(idx))*size(R,1)
        @inbounds R[pos],T[pos]=r[i],t[i]
    end
    return
end

function _nc_gpu_grid(c,pol,ps,ds,cuts,orders)
    fn=pol=="TE" ? RCWA_CUDA.rcwa_TE_grid : RCWA_CUDA.rcwa_TM_grid
    kw=pol=="TE" ? (;) : (;factorization=:li)
    args=(ds,c["f"],c["nr"],c["ng"],c["n1"],c["n2"],c["lambda"],c["N"])
    groups=unique(cuts)
    if length(groups)==1
        return fn(ps,args...;incidence=:littrow,orders,Nc=only(groups),eigensolver=:auto,kw...)
    end
    R=CuArray{Float32}(undef,length(ps),length(ds),length(orders))
    T=similar(R)
    for k in groups
        ids=findall(==(k),cuts)
        r,t=fn(ps[ids],args...;incidence=:littrow,orders,Nc=k,eigensolver=:auto,kw...)
        idx=CuArray(Int32.(ids))
        @cuda threads=256 blocks=cld(length(r),256) _nc_scatter!(R,T,r,t,idx)
    end
    return R,T
end

"""Measure candidate plans on CUDA against a Float64 full-order MKL reference."""
function assess(c,pol,ps,ds,plans,reps)
    pol in ("TE","TM") || throw(ArgumentError("expected TE or TM"))
    reps>0 || throw(ArgumentError("reps must be positive"))
    isempty(plans) && throw(ArgumentError("empty plans"))
    all(p->!isempty(p) && all(k->0<=k<=c["N"],p),plans) ||
        throw(ArgumentError("invalid plan"))
    c["lambda"]/(2*c["n1"]*minimum(ps))<=1 ||
        throw(ArgumentError("Littrow angle outside real range"))
    # Include all potentially propagating orders and the requested output orders.
    bound=floor(Int,max(c["n1"],c["n2"])*maximum(ps)/c["lambda"]+0.5)
    lo=min(-bound,minimum(c["orders"]))
    hi=max(bound,maximum(c["orders"]))
    orders=lo:hi
    cpu=pol=="TE" ? RCWA_MKL.rcwa_TE_grid : RCWA_MKL.rcwa_TM_grid
    kw=pol=="TE" ? (;) : (;factorization=:li)
    ref=cpu(Float64.(ps),Float64.(ds),Float64(c["f"]),Float64(c["nr"]),
        Float64(c["ng"]),Float64(c["n1"]),Float64(c["n2"]),Float64(c["lambda"]),
        Int(c["N"]);incidence=:littrow,orders,Nc=Int(c["N"]),workers=min(16,Threads.nthreads()),kw...)
    function solve(plan,requested=c["orders"])
        cuts=[plan[band(p,length(plan),c)] for p in ps]
        _nc_gpu_grid(c,pol,ps,ds,cuts,requested)
    end
    stats=NamedTuple[]
    for plan in plans
        r,t=map(Array,solve(plan,orders))
        err=dropdims(maximum(max.(abs.(r.-ref[1]),abs.(t.-ref[2]));dims=3);dims=3)
        all(isfinite,err) || error("non-finite GPU error")
        cuts=[plan[band(p,length(plan),c)] for p in ps]
        push!(stats,(worst=maximum(err),failures=count(>(c["tol"]),err),mean_nc=mean(cuts)))
        for _ in 1:2
            solve(plan)
            CUDA.synchronize()
        end
    end
    times=[Float64[] for _ in plans]
    rng=MersenneTwister(c["seed"])
    for _ in 1:reps, i in randperm(rng,length(plans))
        CUDA.synchronize()
        start=time_ns()
        solve(plans[i])
        CUDA.synchronize()
        push!(times[i],(time_ns()-start)/1e6)
    end
    return [(ms=median(times[i]),times=times[i],worst=stats[i].worst,
             failures=stats[i].failures,mean_nc=stats[i].mean_nc) for i in eachindex(plans)]
end
