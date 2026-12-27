# Run after fitting predictors and writing results/predictions.csv.
include("common.jl")
using CUDA
include("../../cpu/mkl.jl")
include("../../cuda/cuda.jl")

function measure(z, pol, nc, ref)
    fn = pol == :TE ? RCWA_CUDA.fast_rcwa_TE : RCWA_CUDA.fast_rcwa_TM
    a = Float32.(z.a)
    kw = pol == :TE ? (;eigensolver=:auto) : (;eigensolver=:auto,factorization=:li)
    call() = fn(a...,z.n,nc;kw...)
    for _ in 1:3
        call()
        CUDA.synchronize()
    end
    times = Float64[]
    for _ in 1:5
        CUDA.synchronize()
        t = time_ns()
        call()
        CUDA.synchronize()
        push!(times,(time_ns()-t)/1e6)
    end
    value = map(Array,call())
    e = err(value,ref)
    isfinite(e) || error("nonfinite output")
    median(times),e,times
end

function safe_measure(z,pol,nc,ref)
    try
        t,e,ts = measure(z,pol,nc,ref)
        (t,e,ts,"ok")
    catch ex
        ex isa InterruptException && rethrow()
        (Inf,Inf,fill(Inf,5),string(nameof(typeof(ex))))
    end
end

function main()
    CUDA.functional() || error("CUDA device required")
    CUDA.allowscalar(false)
    BLAS.set_num_threads(1)
    cases = sample_cases(46281,8)
    lines = readlines(joinpath(OUT,"predictions.csv"))
    header = split(popfirst!(lines),',')
    cols = Dict(Symbol(k)=>i for (i,k) in enumerate(header))
    rows = [split(l,',') for l in lines if !isempty(strip(l))]
    getv(r,k) = r[cols[k]]
    tasks = unique([(Symbol(getv(r,:pol)),parse(Int,getv(r,:id)),
                     parse(Int,getv(r,:Nc))) for r in rows])
    # Include full-spectrum timing once per validation example.
    tasks = unique(vcat(tasks,[(p,i,cases[i].n) for p in (:TE,:TM) for i in eachindex(cases)]))
    shuffle!(MersenneTwister(267),tasks)
    results = Dict{Tuple{Symbol,Int,Int},Tuple{Float64,Float64,Vector{Float64},String}}()
    refs = Dict{Tuple{Symbol,Int},Any}()
    open(joinpath(OUT,"gpu_raw.csv"),"w") do raw
      open(joinpath(OUT,"gpu_tasks.csv"),"w") do summary
        println(raw,"pol,id,N,Nc,round,ms,status")
        println(summary,"pol,id,N,Nc,median_ms,error,status")
        for (pol,id,nc) in tasks
            z = cases[id]
            ref = get!(refs,(pol,id)) do
                fn = pol == :TE ? RCWA_MKL.fast_rcwa_TE : RCWA_MKL.fast_rcwa_TM
                fn(z.a...,z.n,z.n)
            end
            result = safe_measure(z,pol,nc,ref)
            results[(pol,id,nc)] = result
            t,e,ts,status = result
            println(summary,join((pol,id,z.n,nc,t,e,status),","))
            for (j,v) in enumerate(ts)
                println(raw,join((pol,id,z.n,nc,j,v,status),","))
            end
            flush(raw); flush(summary)
        end
      end
    end
    groups = Dict{Tuple{String,String,String},Vector{Tuple{Int,Float64,Float64}}}()
    for r in rows
        pol,id,nc = Symbol(getv(r,:pol)),parse(Int,getv(r,:id)),parse(Int,getv(r,:Nc))
        t,e,_,_ = results[(pol,id,nc)]
        push!(get!(groups,(string(pol),getv(r,:tol),getv(r,:method)),
                    Tuple{Int,Float64,Float64}[]),(nc,t,e))
    end
    open(joinpath(OUT,"gpu_summary.csv"),"w") do io
        println(io,"pol,tol,method,count,exceed_rate,worst_error,mean_Nc,mean_median_ms,failed")
        for ((pol,tol,method),v) in sort(collect(groups);by=first)
            lim = parse(Float64,tol)
            println(io,join((pol,tol,method,length(v),count(x->x[3]>lim,v)/length(v),
                             maximum(x[3] for x in v),mean(x[1] for x in v),
                             mean(x[2] for x in v if isfinite(x[2])),count(x->!isfinite(x[2]),v)),","))
        end
    end
end
main()
