# Isolate host dispatch, device allocation, propagation and status transfer.
# Both paths receive the exact same device-resident modes.
using LinearAlgebra, CUDA, Statistics, Random
include("../cuda/cuda.jl")

function measure_boundary(io,raw,rng,pol,nc)
    N = 40
    p,f,d,nr,ng,n1,n2,wave,angle = 800f0,.3f0,500f0,1.457f0,1f0,1f0,1.457f0,
                                  632.8f0,asin(632.8f0/1600f0)
    l,W,EW = if pol === :TE
        A = RCWA_CUDA.te_scan_matrices(p,f,nr,ng,n1,[wave],[angle],N)
        (RCWA_CUDA.te_scan_modes(A,nc)...,nothing)
    else
        RCWA_CUDA.tm_scan_modes(p,f,nr,ng,n1,[wave],[angle],N,nc)
    end
    runpath(path) = RCWA_CUDA._propagate_single(p,d,n1,n2,wave,angle,N,nc,l,W,EW,path)
    methods = (:cublas,:tiled)
    for path in methods, _ in 1:5
        runpath(path)
        CUDA.synchronize()
    end
    a,b = map(path -> map(Array,runpath(path)),methods)
    delta = maximum(maximum(abs,x-y) for (x,y) in zip(a,b))
    delta < 2e-5 || error("propagation mismatch for $pol Nc=$nc")
    times = zeros(31,2)
    GC.gc(true)
    for sample in axes(times,1), j in randperm(rng,2)
        path = methods[j]
        CUDA.synchronize()
        start = time_ns()
        for _ in 1:7
            runpath(path)
            CUDA.synchronize()
        end
        times[sample,j] = (time_ns()-start)/7000
        println(raw,"$pol,$N,$nc,$path,$sample,$(times[sample,j])")
    end
    old,new = map(median,eachcol(times))
    wins = count(times[:,2] .< times[:,1])
    println(io,"$pol,$N,$nc,$old,$new,$(old/new),$wins,$delta")
end

function boundary_bench()
    CUDA.functional() || error("CUDA device required")
    CUDA.allowscalar(false)
    BLAS.set_num_threads(1)
    rng = MersenneTwister(971)
    out = mkpath(joinpath(@__DIR__,"results_single_point"))
    open(joinpath(out,"boundary.csv"),"w") do io
        open(joinpath(out,"boundary_samples.csv"),"w") do raw
            println(io,"pol,N,Nc,cublas_us,tiled_us,speedup,tiled_wins,max_abs_diff")
            println(raw,"pol,N,Nc,path,sample,us")
            for pol in (:TE,:TM), nc in (0,1,5,6,9,10,15)
                measure_boundary(io,raw,rng,pol,nc)
            end
        end
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && boundary_bench()
