# Use the frozen model on a new period/depth grid without retuning.
include("fit.jl")
using CUDA
include("../../cuda/cuda.jl")
include("../../cpu/mkl.jl")

const PS=collect(604:1000)
const DS=collect(304:700)
const OP=(;incidence=:littrow,orders=-2:2)
const ARGS397=(DS,.3,1.457,1.,1.,1.457,632.8,40)
function plan(model,method)
    # Depth is piecewise constant between tree thresholds. Test the first
    # depth above each threshold, retaining one modal solve per period.
    candidates=Int[1]
    function visit(node)
        haskey(node,"feature") || return
        if node["feature"]==2
            j=searchsortedlast(DS./632.8,node["threshold"])+1
            j<=length(DS) && push!(candidates,j)
        end
        visit(node["left"]);visit(node["right"])
    end
    method==:tree && visit(model["tree"])
    map(PS) do p
        maximum(candidates) do j
            x=features((p,.3,DS[j],1.457,1.,1.,1.457,632.8,asin(632.8/(2p))))
            predict(model,40,x,method)
        end
    end
end
function scatter!(R,T,r,t,idx)
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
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
        return fn(ps,args...;OP...,Nc=only(groups),eigensolver=:auto)
    end
    R=CuArray{Float32}(undef,length(ps),length(ds),5)
    T=similar(R)
    for k in groups
        ids=findall(==(k),cuts)
        r,t=fn(ps[ids],args...;OP...,Nc=k,eigensolver=:auto)
        idx=CuArray(Int32.(ids))
        @cuda threads=256 blocks=cld(length(r),256) scatter!(R,T,r,t,idx)
    end
    R,T
end
function point_error(a,b)
    dropdims(maximum(max.(abs.(a[1]-b[1]),abs.(a[2]-b[2]));dims=3);dims=3)
end
function main()
    CUDA.allowscalar(false)
    BLAS.set_num_threads(1)
    models=TOML.parsefile(joinpath(OUT,"frozen.toml"))
    rng=MersenneTwister(772)
    open(joinpath(OUT,"grid.csv"),"w") do io
      open(joinpath(OUT,"grid_raw.csv"),"w") do raw
        println(io,"pol,tol,method,plan,mean_Nc,distribution,cpu_rate,cpu_worst,gpu_rate,gpu_worst,median_ms,planning_ms")
        println(raw,"pol,plan,round,ms")
        for pol in (:TE,:TM)
            fn=pol==:TE ? RCWA_CUDA.rcwa_TE_grid : RCWA_CUDA.rcwa_TM_grid
            cpu=pol==:TE ? RCWA_MKL.rcwa_TE_grid : RCWA_MKL.rcwa_TM_grid
            jobs=[(tol,m,models[key(pol,40,tol)]) for tol in TOLS for m in METHODS]
            cuts=[plan(model,m) for (_,m,model) in jobs]
            open(joinpath(OUT,"periods_$(pol).csv"),"w") do file
                println(file,"tol,method,period,Nc")
                for (idx,(tol,method,model)) in enumerate(jobs), (j,p) in enumerate(PS)
                    brute=maximum(DS) do d
                        predict(model,40,features((p,.3,d,1.457,1.,1.,1.457,632.8,asin(632.8/(2p)))),method)
                    end
                    @assert cuts[idx][j]==brute
                    println(file,"$tol,$method,$p,$brute")
                end
            end
            plans=unique([cuts;[fill(40,length(PS))]])
            println(pol," plans ",[sort(unique(x)) for x in plans]);flush(stdout)
            ref=cpu(PS,ARGS397...;OP...,workers=16)
            ce=Dict(40=>zeros(length(PS),length(DS)))
            for c in unique(vcat(cuts...))
                c==40 && continue
                ce[c]=point_error(cpu(PS,ARGS397...;OP...,Nc=c,workers=16),ref)
            end
            errs=Matrix{Float64}[]
            for x in plans
                r=map(Array,gpu_grid(fn,x))
                push!(errs,point_error(r,ref))
                @assert all(isfinite,last(errs))
                gpu_grid(fn,x); CUDA.synchronize()
            end
            GC.gc(true)
            times=[Float64[] for _ in plans]
            for rep in 1:5, j in randperm(rng,length(plans))
                CUDA.synchronize()
                start=time_ns()
                gpu_grid(fn,plans[j])
                CUDA.synchronize()
                ms=(time_ns()-start)/1e6
                push!(times[j],ms)
                println(raw,"$pol,$j,$rep,$ms")
                flush(raw)
            end
            for (i,(tol,m,model)) in enumerate(jobs)
                x=cuts[i]
                j=findfirst(==(x),plans)
                e=[ce[x[u]][u,v] for u in eachindex(PS), v in eachindex(DS)]
                hist=join(("$c:$(count(==(c),x))" for c in sort(unique(x))),"|")
                prep=median([1e3*(@elapsed plan(model,m)) for _ in 1:9])
                println(io,join((pol,tol,m,j,mean(x),hist,mean(e.>tol),maximum(e),
                    mean(errs[j].>tol),maximum(errs[j]),median(times[j]),prep),","))
            end
            flush(io)
        end
      end
    end
end
abspath(PROGRAM_FILE)==(@__FILE__) && main()
