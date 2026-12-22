# Independent repeat of the 128-point wavelength case. Keep the API's
# single-worker MKL default separate from parallel CPU throughput.
using CUDA, LinearAlgebra, Statistics, Random
include(joinpath(@__DIR__,"..","rcwa_CUDA.jl"))
include(joinpath(@__DIR__,"pointwise_tm.jl"))

function confirm_tm()
    CUDA.allowscalar(false)
    BLAS.set_num_threads(1)
    workers = min(16,Threads.nthreads())
    args = (1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0)
    waves = collect(range(.68f0,.74f0;length=128))
    angles = fill(.11f0,128)
    scan = (args...,waves,angles,40,5)
    function baseline()
        R,T = CUDA.zeros(Float32,11,128),CUDA.zeros(Float32,11,128)
        for j in eachindex(waves)
            r,t = pointwise_fast_rcwa_TM(args...,waves[j],angles[j],Int32(40),Int32(5))
            copyto!(view(R,:,j),r)
            copyto!(view(T,:,j),t)
        end
        R,T
    end
    # "default" is the historical label for the original single-worker
    # strict path. Pin :strict because the public default is now :li.
    jobs = [
        "old" => baseline,
        "default" => (()->fast_rcwa_TM(scan...;factorization=:strict)),
        "strict_cpu_parallel" => (()->fast_rcwa_TM(scan...;factorization=:strict,workers)),
        "strict_jacobi" => (()->fast_rcwa_TM(scan...;factorization=:strict,eigensolver=:jacobi)),
        "li_cpu" => (()->fast_rcwa_TM(scan...;factorization=:li)),
        "li_cpu_parallel" => (()->fast_rcwa_TM(scan...;factorization=:li,workers)),
        "li_jacobi" => (()->fast_rcwa_TM(scan...;factorization=:li,eigensolver=:jacobi))
    ]
    for (_,fn) in jobs, _ in 1:5
        fn()
        CUDA.synchronize()
    end
    rng = MersenneTwister(7621)
    times = [Float64[] for _ in jobs]
    out = joinpath(@__DIR__,"results_tm")
    mkpath(out)
    open(joinpath(out,"confirm.csv"),"w") do io
        println(io,"method,parallel_workers,sample,us")
        for sample in 1:21, i in randperm(rng,length(jobs))
            label,fn = jobs[i]
            GC.gc(false)
            CUDA.synchronize()
            started = time_ns()
            fn()
            CUDA.synchronize()
            us = (time_ns()-started)/1000
            push!(times[i],us)
            println(io,"$label,$(endswith(label,"_parallel") ? workers : 1),$sample,$us")
        end
    end
    for (i,(name,_)) in enumerate(jobs)
        println(name," median (us) ",median(times[i]))
    end
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    confirm_tm()
end
