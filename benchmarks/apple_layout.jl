# julia --project=apple --threads=auto benchmarks/apple_layout.jl BASE_995dd4f [--confirm]
using Metal, LinearAlgebra, Statistics, Random, TOML, SHA
Metal.functional() || error("Metal required")
Metal.allowscalar(false)
BLAS.set_num_threads(1)
const BASE = abspath(ARGS[1])
const ROOT = dirname(@__DIR__)
module OldCPU end
module OldGPU end
module Current end
for (file,old) in (("rcwa_appl.jl",OldCPU),("rcwa_metal.jl",OldGPU))
    Base.include(old,joinpath(BASE,file))
    Base.include(Current,joinpath(ROOT,file))
end
include(joinpath(ROOT,"test","reference_rcwa.jl"))
include(joinpath(ROOT,"test","tm_reference.jl"))

function workload(api,pol,solver,label,nc)
    gpu = solver != :accelerate
    T = gpu ? Float32 : Float64
    prefix = T.((1,.37,.21,1.65,1.1,1,1.2))
    full = label == :full
    scan = label == :scan
    N = full ? 15 : 40
    fn = getfield(api,Symbol(full ? "rcwa_" : "fast_rcwa_",pol))
    waves = scan ? T.(range(.68,.74;length=128)) : [T(.71)]
    angles = fill(T(.11),length(waves))
    kw = gpu ? (;eigensolver=solver) : (;)
    pol == :TM && (kw = (;kw...,factorization=:li))
    scan && (kw = (;kw...,workers=min(16,Threads.nthreads())))
    args = (prefix...,scan ? waves : waves[1],scan ? angles : angles[1],N)
    full || (args = (args...,nc))
    points = [(prefix...,w,a,N) for (w,a) in zip(waves,angles)]
    return (() -> fn(args...;kw...)),points
end

function run_layout(confirm)
    out = joinpath(@__DIR__,"results_apple_grid",confirm ? "confirm" : "layout")
    mkpath(out)
    rng = MersenneTwister(confirm ? 2703 : 6390)
    open(joinpath(out,"environment.toml"),"w") do io
        env = Dict("julia"=>string(VERSION),"threads"=>Threads.nthreads(),
            "metal"=>string(pkgversion(Metal)),"blas"=>string(BLAS.get_config()),
            "blas_threads"=>BLAS.get_num_threads(),"baseline"=>"995dd4f",
            "warmup"=>3,"samples"=>21,"single_repeats"=>confirm ? 15 : 5)
        for (tag,root) in (("baseline_files",BASE),("current_files",ROOT))
            env[tag] = Dict(relpath(joinpath(d,f),root)=>bytes2hex(sha256(read(joinpath(d,f))))
                for sub in ("apple","cpu","common",".") if isdir(joinpath(root,sub))
                for (d,_,files) in walkdir(joinpath(root,sub)) if sub!="." || normpath(d)==normpath(joinpath(root,"."))
                for f in files if endswith(f,".jl") && (sub!="." || f in ("rcwa_appl.jl","rcwa_metal.jl")))
        end
        TOML.print(io,env)
    end
    raw,summary,accuracy = [open(joinpath(out,f*".csv"),"w") for f in ("samples","summary","accuracy")]
    fields = "pol,solver,case,Nc"
    println(raw,fields,",version,sample,us")
    println(summary,fields,",version,median_us,p10_us,p90_us")
    println(accuracy,fields,",point,DR_vs_old,DT_vs_old,DR_vs_ref,DT_vs_ref,energy_error")
    try
        for pol in (:TE,:TM), (label,nc) in ((:single,1),(:single,5),(:single,9),(:full,15),(:scan,5)),
            solver in (:accelerate,:cpu,:jacobi,:ipt)
            # IPT is TE only and retains at most 19 eigenvectors.
            solver == :ipt && (pol == :TM || nc > 9) && continue
            gpu = solver != :accelerate
            old,points = workload(gpu ? OldGPU : OldCPU,pol,solver,label,nc)
            new,_ = workload(gpu ? Current.RCWA_Metal : Current.RCWA_Appl,pol,solver,label,nc)
            key = "$pol,$solver,$label,$nc"
            println(key); flush(stdout)
            jobs = (old,new)
            for fn in jobs, _ in 1:3
                fn(); gpu && Metal.synchronize()
            end
            times = (Float64[],Float64[])
            reps = label == :scan ? 1 : (confirm ? 15 : 5)
            for i in 1:21, j in randperm(rng,2)
                fn = jobs[j]
                GC.gc(false); gpu && Metal.synchronize()
                start = time_ns()
                for _ in 1:reps
                    fn(); gpu && Metal.synchronize()
                end
                us = (time_ns()-start)/(1000reps)
                push!(times[j],us)
                println(raw,key,",",("old","new")[j],",$i,$us")
            end
            for (v,s) in zip(("old","new"),times)
                println(summary,"$key,$v,$(median(s)),$(quantile(s,.1)),$(quantile(s,.9))")
            end
            host(x) = reshape(Float64.(Array(x)),2nc+1,length(points))
            r,t = host.(new())
            ro,to = host.(old())
            for (i,args) in enumerate(points)
                rr,tt = pol == :TM ? tm_reference(args;Nc=nc,factorization=:li) :
                                      reference_rcwa(false,args;Nc=nc)
                errors = (maximum(abs,r[:,i]-ro[:,i]),maximum(abs,t[:,i]-to[:,i]),
                          maximum(abs,r[:,i]-rr),maximum(abs,t[:,i]-tt),abs(sum(r[:,i]+t[:,i])-1))
                @assert all(isfinite,errors)
                println(accuracy,"$key,$i,",join(errors,","))
            end
            foreach(flush,(raw,summary,accuracy))
        end
    finally
        foreach(close,(raw,summary,accuracy))
    end
end
run_layout("--confirm" in ARGS)
