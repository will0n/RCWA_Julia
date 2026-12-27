# Run with --project=apple. Use exactly the Windows candidates, never its
# timing, calibration errors or holdout labels for Metal selection.
ENV["NC_FAMILY"]="silica"
include("fit.jl")
using Metal
include("../../apple/accelerate.jl")
include("../../apple/metal.jl")
const DIR=mkpath(joinpath(OUT,"metal_latency"))
const PS=collect(604:1000)
const DS=collect(304:700)
const OP=(;incidence=:littrow,orders=-2:2)
const ARGS397=(DS,.3,1.457,1.,1.,1.457,632.8,40)
const SEEDS=(calibration=73019,holdout=84253)
# One model per polarization, tolerance and hardware/solver configuration.
# A policy is a short array of fixed orders for equal-width period bands.
band(p,b)=clamp(1+floor(Int,(p-604)*b/396),1,b)
predict_grid(ps,policy)=[policy[band(p,length(policy))] for p in ps]

function candidates(pol,tol)
    rows=readlines(joinpath(OUT,"latency","scores.csv"))[2:end]
    [parse.(Int,split(r[5],':')) for r in split.(rows,',') if
        r[1]=="calibration" && r[2]==string(pol) && parse(Float64,r[3])==tol]
end
solver(fn,k)=fn===RCWA_Metal.rcwa_TE_grid && k<=9 ? :ipt : :jacobi
function scatter!(R,T,r,t,idx)
    i=Int(thread_position_in_grid_1d())
    if i<=length(r)
        p=(i-1)%length(idx)+1
        pos=idx[p]+((i-1)÷length(idx))*size(R,1)
        @inbounds R[pos],T[pos]=r[i],t[i]
    end
    return
end
function gpu_grid(fn,cuts,ps=PS,ds=DS)
    args=(ds,Base.tail(ARGS397)...)
    groups=unique(cuts)
    if length(groups)==1
        return fn(ps,args...;OP...,Nc=only(groups),eigensolver=solver(fn,only(groups)))
    end
    R=MtlArray{Float32}(undef,length(ps),length(ds),5)
    T=similar(R)
    for k in groups
        ids=findall(==(k),cuts)
        r,t=fn(ps[ids],args...;OP...,Nc=k,eigensolver=solver(fn,k))
        idx=MtlArray(Int32.(ids))
        @metal threads=256 groups=cld(length(r),256) scatter!(R,T,r,t,idx)
    end
    R,T
end
function point_error(a,b)
    dropdims(maximum(max.(abs.(a[1]-b[1]),abs.(a[2]-b[2]));dims=3);dims=3)
end
function mesh(seed)
    rng=MersenneTwister(seed)
    jitter(lo)=lo .+ ((0:396) .+ rand(rng,397)).*(396/397)
    jitter(604),jitter(304)
end

function assess(pol,ps,ds,models,phase,log,raw)
    cpu=pol==:TE ? RCWA_Appl.rcwa_TE_grid : RCWA_Appl.rcwa_TM_grid
    fn=pol==:TE ? RCWA_Metal.rcwa_TE_grid : RCWA_Metal.rcwa_TM_grid
    ref=cpu(ps,ds,Base.tail(ARGS397)...;OP...,workers=min(16,Threads.nthreads()))
    # Benchmark policy lookup, grouping, modal solve, propagation, and GPU scatter together.
    solve(p)=gpu_grid(fn,predict_grid(ps,p),ps,ds)
    ids=sort(collect(keys(models));by=string)
    policies=unique([models[i] for i in ids])
    times=[Float64[] for p in policies]
    errors=Matrix{Float64}[]
    for policy in policies
        println("warm ",phase," ",pol," ",policy);flush(stdout)
        r=map(Array,solve(policy))
        push!(errors,point_error(r,ref))
        @assert all(isfinite,last(errors))
        Metal.synchronize()
    end
    rng=MersenneTwister(941)
    for rep in 1:9, j in randperm(rng,length(policies))
        Metal.synchronize()
        start=time_ns()
        solve(policies[j])
        Metal.synchronize()
        ms=(time_ns()-start)/1e6
        push!(times[j],ms)
        println(raw,join((phase,pol,join(policies[j],":"),rep,ms),","))
        flush(raw)
    end
    measured=Dict{eltype(ids),NamedTuple}()
    for id in ids
        tol,name=id
        j=findfirst(==(models[id]),policies)
        v=times[j]
        e=errors[j]
        nc=predict_grid(ps,policies[j])
        row=(;ms=median(v),worst=maximum(e),fail=count(>(tol),e),mean_nc=mean(nc))
        measured[id]=row
        println(log,join((phase,pol,tol,name,join(policies[j],":"),length(unique(nc)),
                    row.mean_nc,row.fail,row.worst,row.ms,quantile(v,.25),quantile(v,.75)),","))
    end
    flush(log)
    measured
end

function study(pol)
    BLAS.set_num_threads(1)
    cp,cd=mesh(SEEDS.calibration)
    vp,vd=mesh(SEEDS.holdout)
    fp,fd=mesh(175003)
    for axes in ((cp,vp,PS,fp),(cd,vd,DS,fd))
        @assert all(isempty(intersect(axes[i],axes[j])) for i in 1:4 for j in 1:i-1)
    end
    open(joinpath(DIR,"$(pol)_scores.csv"),"w") do log
      open(joinpath(DIR,"$(pol)_raw.csv"),"w") do raw
        println(log,"phase,pol,tol,method,policy,groups,mean_Nc,fail,max_error,median_ms,p25_ms,p75_ms")
        println(raw,"phase,pol,policy,round,ms")
        options=Dict((tol,"candidate$i")=>policy for tol in TOLS for (i,policy) in enumerate(candidates(pol,tol)))
        score=assess(pol,cp,cd,options,:calibration,log,raw)
        chosen=Dict{String,Vector{Int}}()
        function pick(ids)
            best=minimum(score[id].ms for id in ids)
            tied=filter(id->score[id].ms<=1.03best,ids)
            first(sort(tied;by=id->(length(unique(options[id])),length(options[id]),score[id].worst,string(id))))
        end
        for tol in TOLS
            ids=filter(id->id[1]==tol,collect(keys(score)))
            eligible=filter(id->score[id].fail==0,ids)
            if isempty(eligible)
                chosen["$(tol)_infeasible"]=options[first(sort(ids;by=id->score[id].worst))]
                continue
            end
            chosen["$(tol)_latency"]=options[pick(eligible)]
            chosen["$(tol)_min_nc"]=options[first(sort(eligible;by=id->(score[id].mean_nc,length(options[id]),string(id))))]
            uniform=filter(id->length(options[id])==1,eligible)
            isempty(uniform) || (chosen["$(tol)_uniform"]=options[first(sort(uniform;by=id->score[id].ms))])
            safe=filter(id->score[id].worst<=0.9tol,eligible)
            isempty(safe) || (chosen["$(tol)_guard"]=options[pick(safe)])
        end
        path=joinpath(DIR,"$(pol).toml")
        open(io->TOML.print(io,chosen;sorted=true),path,"w")
        frozen=TOML.parsefile(path)
        plans=Dict((parse(Float64,first(split(key,'_'))),String(split(key,'_';limit=2)[2]))=>Int.(v) for (key,v) in frozen)
        assess(pol,vp,vd,plans,:holdout,log,raw)
        assess(pol,PS,DS,plans,:integer,log,raw)
        if pol==:TM
            selected=filter(kv->first(kv)[1]==1e-5 && first(kv)[2] in ("latency","guard","infeasible"),plans)
            assess(pol,fp,fd,selected,:fresh,log,raw)
        end
      end
    end
end
for pol in (isempty(ARGS) ? (:TE,:TM) : Symbol.(ARGS))
    study(pol)
end
