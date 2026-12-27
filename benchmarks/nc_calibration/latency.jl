# Run offline from the repo root. No production functions are extended here.
ENV["NC_FAMILY"]="silica"
include("grid.jl")
const DIR=mkpath(joinpath(OUT,"latency"))
const SEEDS=(calibration=73019,holdout=84253)
# One model per polarization, tolerance and hardware/solver configuration.
# A policy is a short array of fixed orders for equal-width period bands.
band(p,b)=clamp(1+floor(Int,(p-604)*b/396),1,b)
predict_grid(ps,policy)=[policy[band(p,length(policy))] for p in ps]
function candidates(pol,tol)
    z=sample_cases(92173,32)
    e=read_errors("train",pol,z)
    plans=Vector{Int}[]
    # Each band must pass for every sampled depth. Check the actual selected
    # order because a larger Nc can have a larger error.
    for b in (1,4,8,16), budget in (tol,0.90tol)
        policy=Int[]
        for j in 1:b
            ids=findall(x->band(x.a[1],b)==j,z)
            @assert !isempty(ids)
            feasible=[k for k in choices(40) if all(i->k>=z[i].x[7] && e[i][k]<=budget,ids)]
            push!(policy,minimum(feasible))
            if b==1 && policy[1]<15
                alt=findfirst(k->policy[1]<k<=15,feasible)
                isnothing(alt) || push!(plans,[feasible[alt]])
            end
        end
        push!(plans,policy)
    end
    push!(plans,[40])
    # Collapse equivalent plans in favour of simpler ones.
    sort!(plans;by=x->(length(x),sum(x)))
    unique(p->predict_grid(PS,p),plans)
end

function mesh(seed)
    rng=MersenneTwister(seed)
    jitter(lo)=lo .+ ((0:396) .+ rand(rng,397)).*(396/397)
    jitter(604),jitter(304)
end

function assess(pol,ps,ds,models,phase,log,raw)
    cpu=pol==:TE ? RCWA_MKL.rcwa_TE_grid : RCWA_MKL.rcwa_TM_grid
    fn=pol==:TE ? RCWA_CUDA.rcwa_TE_grid : RCWA_CUDA.rcwa_TM_grid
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
        solve(policy); CUDA.synchronize()
    end
    rng=MersenneTwister(941)
    for rep in 1:5, j in randperm(rng,length(policies))
        CUDA.synchronize()
        start=time_ns()
        solve(policies[j])
        CUDA.synchronize()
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
function study()
    BLAS.set_num_threads(1)
    CUDA.functional() || error("CUDA required")
    CUDA.allowscalar(false)
    cp,cd=mesh(SEEDS.calibration)
    vp,vd=mesh(SEEDS.holdout)
    for (x,y,z) in ((cp,vp,PS),(cd,vd,DS))
        @assert isempty(intersect(x,y)) && isempty(intersect(x,z)) && isempty(intersect(y,z))
    end
    open(joinpath(DIR,"scores.csv"),"w") do log
      open(joinpath(DIR,"raw.csv"),"w") do raw
        println(log,"phase,pol,tol,method,policy,groups,mean_Nc,fail,max_error,median_ms,p25_ms,p75_ms")
        println(raw,"phase,pol,policy,round,ms")
        for pol in (:TE,:TM)
            options=Dict((tol,"candidate$i")=>policy for tol in TOLS for (i,policy) in enumerate(candidates(pol,tol)))
            score=assess(pol,cp,cd,options,:calibration,log,raw)
            chosen=Dict{String,Vector{Int}}()
            for tol in TOLS
                eligible=filter(id->id[1]==tol && score[id].fail==0,collect(keys(score)))
                isempty(eligible) && error("no feasible policy for $pol $tol")
                best=minimum(score[id].ms for id in eligible)
                tied=filter(id->score[id].ms<=1.03best,eligible)
                # Within the timing noise band, prefer fewer groups and
                # smaller tables, then the plan with more error headroom.
                pick=first(sort(tied;by=id->(length(unique(options[id])),length(options[id]),score[id].worst,string(id))))
                smallest=first(sort(eligible;by=id->(score[id].mean_nc,length(options[id]),string(id))))
                uniform=first(sort(filter(id->length(options[id])==1,eligible);by=id->score[id].ms))
                for (name,id) in (("latency",pick),("min_nc",smallest),("uniform",uniform))
                    chosen["$(tol)_$name"]=options[id]
                end
            end
            path=joinpath(DIR,"$(pol).toml")
            open(io->TOML.print(io,chosen;sorted=true),path,"w")
            frozen=TOML.parsefile(path)
            plans=Dict((tol,name)=>Int.(frozen["$(tol)_$name"]) for tol in TOLS for name in ("latency","min_nc","uniform"))
            assess(pol,vp,vd,plans,:holdout,log,raw)
            assess(pol,PS,DS,plans,:integer,log,raw)
        end
      end
    end
end
abspath(PROGRAM_FILE)==(@__FILE__) && study()
