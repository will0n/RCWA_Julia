include("fit.jl")

function summarize()
    tasks=Dict{Tuple{Symbol,Int,Int},Tuple{Float64,Float64}}()
    for line in readlines(joinpath(OUT,"gpu_tasks.csv"))[2:end]
        p,i,n,c,t,e,s=split(line,',')
        tasks[Symbol(p),parse(Int,i),parse(Int,c)]=(parse(Float64,t),parse(Float64,e))
    end
    cases=sample_cases(46281,8)
    trainset=sample_cases(92173,32)
    models=TOML.parsefile(joinpath(OUT,"frozen.toml"))
    open(joinpath(OUT,"validation_summary.csv"),"w") do io
      open(joinpath(OUT,"strata.csv"),"w") do detail
        println(io,"pol,tol,method,train_fail,validation_fail,cpu_rate,cpu_worst,cpu_worst_id,gpu_fail,gpu_rate,gpu_worst,gpu_worst_id,mean_Nc,full_rate,ms,speedup")
        println(detail,"pol,tol,method,stratum,count,mean_Nc,cpu_fail,gpu_fail,cpu_max,gpu_max,ms")
        for pol in (:TE,:TM)
            trainerr=read_errors("train",pol,trainset)
            valerr=read_errors("validation",pol,cases)
            base=mean(tasks[pol,i,z.n][1] for (i,z) in enumerate(cases))
            for tol in TOLS, method in (METHODS...,:full)
                choose(z)=method==:full ? z.n : predict(models[key(pol,z.n,tol)],z.n,z.x,method)
                tfail=count(i->trainerr[i][choose(trainset[i])]>tol,eachindex(trainset))
                cs=choose.(cases)
                cpu=[valerr[i][c] for (i,c) in enumerate(cs)]
                g=[tasks[pol,i,c] for (i,c) in enumerate(cs)]
                gpu=last.(g)
                ts=first.(g)
                full=mean(c==z.n for (z,c) in zip(cases,cs))
                println(io,join((pol,tol,method,tfail,count(>(tol),cpu),mean(cpu.>tol),
                    maximum(cpu),argmax(cpu),count(>(tol),gpu),mean(gpu.>tol),maximum(gpu),argmax(gpu),
                    mean(cs),full,mean(ts),base/mean(ts)),","))
                for field in (:n,:inc,:band), v in unique(getproperty.(cases,field))
                    idx=findall(z->getproperty(z,field)==v,cases)
                    println(detail,join((pol,tol,method,"$(field)_$v",length(idx),mean(cs[idx]),
                        count(>(tol),cpu[idx]),count(>(tol),gpu[idx]),maximum(cpu[idx]),
                        maximum(gpu[idx]),mean(ts[idx])),","))
                end
            end
        end
      end
    end
end
summarize()
