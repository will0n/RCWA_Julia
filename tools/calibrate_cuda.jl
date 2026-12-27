module NCCUDA
using ..NCCalibration: RCWA_MKL, band, physics_axes
using CUDA, LinearAlgebra, Random, Statistics, TOML
include("../cuda/cuda.jl")
include("nc/device.jl")
export tune_cuda

function record(p,s)
    Dict{String,Any}("policy"=>p,"ms"=>s.ms,"times"=>s.times,"worst"=>s.worst,
                     "failures"=>s.failures,"mean_nc"=>s.mean_nc)
end

function tune_cuda(model; validation_side=397)
    validation_side isa Integer && validation_side>=16 ||
        throw(ArgumentError("validation_side must be an integer ≥ 16 to cover the period bands"))
    c=model["config"]
    side,reps=Dict("quick"=>(64,3),"standard"=>(192,5),"strict"=>(397,9))[c["mode"]]
    ps,ds=physics_axes(c,side,c["seed"]+1)
    vp,vd=physics_axes(c,validation_side,c["seed"]+2)
    out=deepcopy(model)
    out["device"]=Dict("gpu"=>CUDA.name(CUDA.device()),"cuda"=>string(pkgversion(CUDA)),
        "julia"=>string(VERSION),"threads"=>Threads.nthreads(),"blas"=>BLAS.get_num_threads(),
        "calibration_side"=>side,"validation_side"=>validation_side,"reps"=>reps)
    results=out["results"]=Dict{String,Any}()
    for pol in c["pols"]
        plans=[Int.(p) for p in model["plans"][pol]]
        plans=unique(p->[p[band(x,length(p),c)] for x in ps],plans)
        println("Tuning ",pol," ",plans);flush(stdout)
        t=@elapsed stats=assess(c,pol,ps,ds,plans,reps)
        valid=findall(s->s.worst<=c["tol"]*c["safety"],stats)
        r=results[pol]=Dict{String,Any}("tune_seconds"=>t,"validated"=>false,
            "candidates"=>record.(plans,stats))
        if isempty(valid)
            r["reason"]="no GPU candidate within safety margin"
            continue
        end
        fastest(ids)=ids[argmin([stats[i].ms for i in ids])]
        flat=filter(i->length(plans[i])==1,valid)
        best=fastest(valid)
        tied=filter(i->stats[i].ms<=1.03*stats[best].ms,valid)
        pick=first(sort(tied;by=i->(length(unique(plans[i])),length(plans[i]),stats[i].worst)))
        r["selected"]=plans[pick]
        chosen=[pick]
        if !isempty(flat)
            r["uniform"]=plans[fastest(flat)]
            push!(chosen,fastest(flat))
        end
        ids=unique(chosen)
        for i in ids
            b=length(plans[i])
            length(unique(band(x,b,c) for x in vp))==b ||
                throw(ArgumentError("validation grid missed a period band, use a multiple of 16"))
        end
        v=@elapsed check=assess(c,pol,vp,vd,plans[ids],reps)
        r["validation_seconds"]=v
        r["holdout"]=record.(plans[ids],check)
        r["validated"]=check[1].failures==0
        r["validated"] || (r["reason"]="independent holdout failed")
        println(pol," ",r["selected"]," ",check[1]," uniform ms ",check[end].ms);flush(stdout)
    end
    out
end
end
