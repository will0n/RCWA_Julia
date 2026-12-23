# julia benchmarks/mkl_tm.jl
# Float64, one BLAS thread. The historical source is loaded without changing
# the working tree. Scan timings include the complete scalar CPU calls.
using LinearAlgebra, Statistics, Random, TOML, SHA

module HistoricalMKL end
module CurrentMKL end
const ROOT = dirname(@__DIR__)
const OLD_SOURCE = read(`git -C $ROOT show 5e62cbc:rcwa_MKL.jl`, String)
const NEW_SOURCE = read(joinpath(ROOT,"rcwa_MKL.jl"),String)
Base.include_string(HistoricalMKL,OLD_SOURCE,joinpath(ROOT,"historical_mkl.jl"))
Base.include_string(CurrentMKL,NEW_SOURCE,joinpath(ROOT,"rcwa_MKL.jl"))
include(joinpath(ROOT,"test","tm_reference.jl"))

function mkl_tm_bench()
    BLAS.set_num_threads(1)
    out=joinpath(@__DIR__,"results_mkl_tm")
    mkpath(out)
    open(joinpath(out,"environment.toml"),"w") do io
        TOML.print(io,Dict("julia"=>string(VERSION),"blas"=>string(BLAS.get_config()),
            "blas_threads"=>BLAS.get_num_threads(),"julia_threads"=>Threads.nthreads(),
            "baseline_commit"=>"5e62cbc","baseline_sha256"=>bytes2hex(sha256(OLD_SOURCE)),
            "current_sha256"=>bytes2hex(sha256(NEW_SOURCE)),"warmups"=>5,"samples"=>21,
            "scalar_repeats"=>10,
            "timing"=>"Randomized interleaved complete Float64 CPU calls, wall microseconds. Scan loops over 128 wavelengths.",
            "accuracy"=>"Float64 physical-basis reference, same operator and Nc. Old uses direct_p with transformed-basis cropping; high-order reference is full Li N=256."))
    end
    raw,summary,accuracy=[open(joinpath(out,f),"w") for f in
                          ("samples.csv","summary.csv","accuracy.csv")]
    println(raw,"case,N,Nc,points,method,sample,us")
    println(summary,"case,N,Nc,points,method,median_us,p10_us,p90_us")
    println(accuracy,"case,N,Nc,points,method,point,DR_vs_corrected_same_operator,DT_vs_corrected_same_operator,DR_vs_high_li,DT_vs_high_li,energy_error,DR_vs_old,DT_vs_old")
    rng=MersenneTwister(916)
    function record(label,N,nc,n,jobs)
        for (_,fn) in jobs, _ in 1:5
            fn()
        end
        times=[Float64[] for _ in jobs]
        repeats = n == 1 ? 10 : 1
        for sample in 1:21, j in randperm(rng,length(jobs))
            GC.gc(false)
            t=time_ns()
            for _ in 1:repeats
                jobs[j][2]()
            end
            push!(times[j],(time_ns()-t)/(1000*repeats))
        end
        for (j,(name,_)) in enumerate(jobs)
            t=times[j]
            for (i,v) in enumerate(t)
                println(raw,"$label,$N,$nc,$n,$name,$i,$v")
            end
            println(summary,"$label,$N,$nc,$n,$name,$(median(t)),$(quantile(t,.1)),$(quantile(t,.9))")
        end
        flush(raw);flush(summary)
    end
    # Match physical order indices and include orders propagating on either side.
    function high_error(r,t,rr,tt,args,nc,high)
        _,_,_,_,_,n1,n2,wl,theta,_=args
        orders=[m for m in -min(nc,high):min(nc,high)
                if abs(n1*sin(theta)-m*wl/args[1]) < max(n1,n2)]
        maximum(abs(r[m+nc+1]-rr[m+high+1]) for m in orders),
        maximum(abs(t[m+nc+1]-tt[m+high+1]) for m in orders)
    end
    try
        high=256
        for (label,nr) in (("dielectric",1.65),("high_contrast",3.5))
            base=(1.0,.37,.21,nr,1.1,1.0,1.2,.71,.11,40)
            highargs=(base[1:9]...,high)
            hr,ht=tm_reference(highargs;Nc=high,factorization=:li)
            for nc in (1,5,9,40)
                # Full-order APIs are tested separately from the truncated API.
                full=nc==40
                old=full ? (()->HistoricalMKL.rcwa_TM(base...)) :
                           (()->HistoricalMKL.fast_rcwa_TM(base...,nc))
                method = full ? CurrentMKL.rcwa_TM : CurrentMKL.fast_rcwa_TM
                make = f -> full ? (() -> method(base...;factorization=f)) :
                                    (() -> method(base...,nc;factorization=f))
                default = full ? (() -> method(base...)) : (() -> method(base...,nc))
                jobs=[("old",old),("direct_p",make(:direct_p)),("strict",make(:strict)),
                      ("li_default",default)]
                labelcase=label*(full ? "_full" : "_fast")
                record(labelcase,40,nc,1,jobs)
                refs=Dict(f=>tm_reference(base;Nc=nc,factorization=f) for f in (:direct_p,:strict,:li))
                ro,to=old()
                for (name,fn) in jobs
                    r,t=fn()
                    f=name in ("old","direct_p") ? :direct_p : name=="strict" ? :strict : :li
                    rr,tt=refs[f]
                    er,et=maximum(abs.(r-rr)),maximum(abs.(t-tt))
                    hrerr,hterr=high_error(r,t,hr,ht,base,nc,high)
                    en=abs(sum(r)+sum(t)-1)
                    dr=maximum(abs.(r-ro))
                    dt=maximum(abs.(t-to))
                    println(accuracy,"$labelcase,40,$nc,1,$name,1,$er,$et,$hrerr,$hterr,$en,$dr,$dt")
                end
                flush(accuracy)
            end
        end
        # Reuse each wavelength's independent reference for all implementations.
        waves=collect(range(.68,.74;length=128)); nc=5
        args(i)=(1.0,.37,.21,1.65,1.1,1.0,1.2,waves[i],.11,40)
        oldscan=()->[HistoricalMKL.fast_rcwa_TM(args(i)...,nc) for i in eachindex(waves)]
        scan=f->(() -> [CurrentMKL.fast_rcwa_TM(args(i)...,nc;factorization=f) for i in eachindex(waves)])
        defaultscan=()->[CurrentMKL.fast_rcwa_TM(args(i)...,nc) for i in eachindex(waves)]
        jobs=[("old",oldscan),("direct_p",scan(:direct_p)),("strict",scan(:strict)),
              ("li_default",defaultscan)]
        record("wavelength",40,nc,128,jobs)
        refs=Dict(f=>[tm_reference(args(i);Nc=nc,factorization=f) for i in eachindex(waves)]
                  for f in (:direct_p,:strict,:li))
        oldresults=oldscan()
        for (name,fn) in jobs
            f=name in ("old","direct_p") ? :direct_p : name=="strict" ? :strict : :li
            results=fn()
            for i in eachindex(waves)
                r,t=results[i]; rr,tt=refs[f][i]; ro,to=oldresults[i]
                er,et=maximum(abs.(r-rr)),maximum(abs.(t-tt))
                en=abs(sum(r)+sum(t)-1)
                dr=maximum(abs.(r-ro))
                dt=maximum(abs.(t-to))
                println(accuracy,"wavelength,40,$nc,128,$name,$i,$er,$et,,,$en,$dr,$dt")
            end
        end
    finally
        close(raw);close(summary);close(accuracy)
    end
    println("Results: $out")
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    mkl_tm_bench()
end
