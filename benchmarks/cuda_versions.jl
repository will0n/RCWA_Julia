# Run once per Julia project environment, passing a shared temporary directory.
using CUDA, LinearAlgebra, Statistics, Random, SHA
include("../cuda/cuda.jl")
include("../cpu/mkl.jl")

function run_versions()
    CUDA.functional() || error("CUDA device required")
    CUDA.allowscalar(false)
    BLAS.set_num_threads(1)
    length(ARGS) == 1 || error("pass a shared output directory")
    shared = abspath(ARGS[1])
    mkpath(shared)
    version = string(pkgversion(CUDA))
    out = mkpath(joinpath(@__DIR__, "results_cuda_versions", version))
    raw = open(joinpath(out, "samples.csv"), "w")
    summary = open(joinpath(out, "summary.csv"), "w")
    binname = "cuda_" * replace(version, '.' => '_') * ".bin"
    binpath = joinpath(shared, binname)
    bins = open(binpath, "w")
    println(summary, "case,pol,N,Nc,solver,median_us,p25_us,p75_us,DR_ref,DT_ref,offset_bytes,length_bytes")
    println(raw, "case,pol,N,Nc,solver,round,us")
    rng = MersenneTwister(402)
    offset = Ref(0)
    function record(case, pol, N, Nc, solver, result, reference, times)
        r, t = Float32.(Array(result[1])), Float32.(Array(result[2]))
        er = maximum(abs, Float64.(r) .- Float64.(reference[1]))
        et = maximum(abs, Float64.(t) .- Float64.(reference[2]))
        @assert isfinite(er) && isfinite(et)
        start = offset[]
        write(bins, r)
        write(bins, t)
        bytes = (length(r) + length(t)) * sizeof(Float32)
        offset[] += bytes
        println(summary, join((case, pol, N, Nc, solver, median(times),
            quantile(times,.25), quantile(times,.75), er, et, start, bytes), ","))
    end
    try
        p,f,d,nr,ng,n1,n2,wave = Float32.((600,.5,500,1.457,1,1,1.457,632.8))
        angle = asin(.5f0*wave/(n1*p))
        for pol in (:TE,:TM)
            fn = pol === :TE ? RCWA_CUDA.fast_rcwa_TE : RCWA_CUDA.fast_rcwa_TM
            cpu = pol === :TE ? RCWA_MKL.fast_rcwa_TE : RCWA_MKL.fast_rcwa_TM
            args = (p,f,d,nr,ng,n1,n2,wave,angle,Int32(40),Int32(3))
            ref = cpu(Float64.(args[1:9])...,40,3)
            solvers = pol === :TE ? (:cpu,:auto,:jacobi,:ipt) : (:cpu,:auto,:jacobi)
            times = Dict(s => Float64[] for s in solvers)
            for s in solvers, _ in 1:4
                fn(args...;eigensolver=s)
                CUDA.synchronize()
            end
            GC.gc(true)
            for round in 1:31, s in shuffle(rng,collect(solvers)), rep in 1:5
                CUDA.synchronize()
                start = time_ns()
                result = fn(args...;eigensolver=s)
                CUDA.synchronize()
                us = (time_ns()-start)/1000
                push!(times[s], us)
                println(raw, "single,$pol,40,3,$s,$round.$rep,$us")
            end
            for s in solvers
                result = fn(args...;eigensolver=s)
                CUDA.synchronize()
                record("single",pol,40,3,s,result,ref,times[s])
            end
        end
        periods,depths = 604:4:1000,304:4:700
        gridargs = (periods,depths,.3,1.457,1.,1.,1.457,632.8)
        for pol in (:TE,:TM), (N,Nc) in ((15,15),(40,3),(40,5))
            fn = pol === :TE ? RCWA_CUDA.rcwa_TE_grid : RCWA_CUDA.rcwa_TM_grid
            cpu = pol === :TE ? RCWA_MKL.rcwa_TE_grid : RCWA_MKL.rcwa_TM_grid
            ref = cpu(gridargs...,N;Nc,orders=-2:2,incidence=:littrow,workers=16)
            solvers = pol === :TE && Nc <= 9 ? (:cpu,:auto,:jacobi,:ipt) : (:cpu,:auto,:jacobi)
            run(s) = fn(gridargs...,N;Nc,orders=-2:2,incidence=:littrow,
                        batch_size=1024,eigensolver=s)
            times = Dict(s => Float64[] for s in solvers)
            for s in solvers, _ in 1:3
                run(s)
                CUDA.synchronize()
            end
            GC.gc(true)
            for round in 1:11, s in shuffle(rng,collect(solvers))
                CUDA.synchronize()
                start = time_ns()
                result = run(s)
                CUDA.synchronize()
                us = (time_ns()-start)/1000
                push!(times[s],us)
                println(raw,"grid,$pol,$N,$Nc,$s,$round,$us")
            end
            for s in solvers
                record("grid",pol,N,Nc,s,run(s),ref,times[s])
            end
        end
        close(bins)
        open(joinpath(out,"environment.txt"),"w") do env
            println(env,"cuda_version=$version")
            println(env,"julia_version=$VERSION")
            println(env,"gpu=$(CUDA.name(CUDA.device()))")
            println(env,"bin_file=$binname")
            println(env,"bin_sha256="*bytes2hex(sha256(read(binpath))))
        end
    finally
        isopen(bins) && close(bins)
        close(raw)
        close(summary)
    end
end
run_versions()
