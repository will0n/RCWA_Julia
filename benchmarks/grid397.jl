# julia --project=. --threads=16 benchmarks/grid397.jl BASELINE_ROOT
using CUDA, LinearAlgebra, Statistics, Random
length(ARGS)==1 || error("Pass a snapshot of 41a45e1")
module Baseline end
Base.include(Baseline,joinpath(abspath(ARGS[1]),"cuda","cuda.jl"))
include("../cpu/mkl.jl")
include("../cuda/cuda.jl")

function main()
    CUDA.functional() || error("CUDA required")
    CUDA.allowscalar(false)
    BLAS.set_num_threads(1)
    out=mkpath(joinpath(@__DIR__,"results_grid397",string(pkgversion(CUDA))))
    args=(604:1000,304:700,.3,1.457,1.,1.,1.457,632.8,40)
    opts=(;incidence=:littrow,Nc=3,orders=-2:2)
    rng=MersenneTwister(397)
    open(joinpath(out,"summary.csv"),"w") do summary
      open(joinpath(out,"raw.csv"),"w") do raw
        println(summary,"pol,solver,version,batch,min_ms,median_ms,p25_ms,p75_ms,bytes,DR_old,DT_old,DR_ref,DT_ref,energy_error")
        println(raw,"pol,solver,version,batch,round,ms,bytes")
        for pol in (:TE,:TM), solver in (:cpu,:auto)
            old=pol===:TE ? Baseline.RCWA_CUDA.rcwa_TE_grid : Baseline.RCWA_CUDA.rcwa_TM_grid
            new=pol===:TE ? RCWA_CUDA.rcwa_TE_grid : RCWA_CUDA.rcwa_TM_grid
            cpu=pol===:TE ? RCWA_MKL.rcwa_TE_grid : RCWA_MKL.rcwa_TM_grid
            kw=pol===:TM ? (;factorization=:li) : (;)
            ref=cpu(args...;opts...,kw...,workers=min(16,Threads.nthreads()))
            jobs=[("old","1024",()->old(args...;opts...,kw...,eigensolver=solver,batch_size=1024)),
                  ("new","1024",()->new(args...;opts...,kw...,eigensolver=solver,batch_size=1024)),
                  ("new","auto",()->new(args...;opts...,kw...,eigensolver=solver))]
            for (_,_,fn) in jobs, _ in 1:3
                fn(); CUDA.synchronize()
            end
            GC.gc(true)
            times=[Float64[] for _ in jobs]
            allocations=[Int[] for _ in jobs]
            for rep in 1:9, i in randperm(rng,length(jobs))
                ver,batch,fn=jobs[i]
                CUDA.synchronize()
                t=time_ns()
                bytes=@allocated begin
                    fn(); CUDA.synchronize()
                end
                ms=(time_ns()-t)/1e6
                push!(times[i],ms);push!(allocations[i],bytes)
                println(raw,join((pol,solver,ver,batch,rep,ms,bytes),","))
            end
            baseline=map(Array,jobs[1][3]())
            for (i,(ver,batch,fn)) in enumerate(jobs)
                r,t=map(Array,fn())
                dr,dt=maximum(abs,r-baseline[1]),maximum(abs,t-baseline[2])
                er,et=maximum(abs,r-ref[1]),maximum(abs,t-ref[2])
                rf,tf=map(Array,(ver=="old" ? old : new)(args...;
                    incidence=:littrow,Nc=3,orders=-3:3,kw...,eigensolver=solver,
                    batch_size=batch=="auto" ? :auto : 1024))
                energy=maximum(abs,sum(Float64.(rf).+Float64.(tf);dims=3).-1)
                @assert all(isfinite,(dr,dt,er,et,energy))
                @assert max(dr,dt) < 2e-5
                ts=times[i]
                println(summary,join((pol,solver,ver,batch,minimum(ts),median(ts),
                    quantile(ts,.25),quantile(ts,.75),median(allocations[i]),
                    dr,dt,er,et,energy),","))
            end
            flush(raw);flush(summary)
        end
      end
    end
end
main()
