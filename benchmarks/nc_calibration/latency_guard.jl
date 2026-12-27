# Post-hoc sensitivity check, not part of the original held-out experiment.
include("latency.jl")
function guard()
    BLAS.set_num_threads(1)
    CUDA.allowscalar(false)
    tol=1e-5
    rows=[split(line,',') for line in readlines(joinpath(DIR,"scores.csv"))[2:end]]
    # Use only calibration timing and error to select both plans.
    ok=filter(r->r[1]=="calibration" && r[2]=="TM" && parse(Float64,r[3])==tol &&
                parse(Float64,r[9])<=0.9tol,rows)
    best=minimum(r->parse(Float64,r[10]),ok)
    within=filter(r->parse(Float64,r[10])<=1.03best,ok)
    pick=first(sort(within;by=r->(parse(Int,r[6]),length(split(r[5],':')),parse(Float64,r[9]))))
    guarded=parse.(Int,split(pick[5],':'))
    original=Int.(TOML.parsefile(joinpath(DIR,"TM.toml"))["1.0e-5_latency"])
    open(io->TOML.print(io,Dict("guard"=>guarded,"original"=>original,"seed"=>175003)),
         joinpath(DIR,"guard.toml"),"w")
    models=Dict((tol,"guard")=>guarded,(tol,"original")=>original)
    vp,vd=mesh(175003)
    for seed in SEEDS
        p,d=mesh(seed)
        @assert isempty(intersect(vp,p)) && isempty(intersect(vd,d))
    end
    which=only(ARGS)
    which in ("fresh","integer") || error("expected fresh or integer")
    open(joinpath(DIR,"guard_$(which)_scores.csv"),"w") do log
        open(joinpath(DIR,"guard_$(which)_raw.csv"),"w") do raw
            println(log,readline(joinpath(DIR,"scores.csv")))
            println(raw,readline(joinpath(DIR,"raw.csv")))
            which=="fresh" && assess(:TM,vp,vd,models,:fresh,log,raw)
            which=="integer" && assess(:TM,PS,DS,models,:integer,log,raw)
        end
    end
end
guard()
