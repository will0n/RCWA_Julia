# julia --project=. --threads=16 benchmarks/cuda_auto_grid.jl
using CUDA, LinearAlgebra, Statistics, Random
include("../cuda/cuda.jl")
include("../cpu/mkl.jl")
const GPUGrid = RCWA_CUDA
function sweep()
    CUDA.allowscalar(false)
    BLAS.set_num_threads(1)
    Threads.nthreads() >= 16 || error("use --threads=16")
    rng = MersenneTwister(718)
    periods,depths = 604:4:1000,304:4:700
    args = (periods,depths,.3,1.457,1.,1.,1.457,632.8)
    out = mkpath(joinpath(@__DIR__,"results_cuda_auto_grid"))
    files = [open(joinpath(out,f*".csv"),"w") for f in ("summary","samples")]
    summary,raw = files
    println(summary,"pol,N,Nc,selected,solver,median_ms,p25_ms,p75_ms,DR_ref,DT_ref,vs_selected")
    println(raw,"pol,N,Nc,solver,round,ms")
    try
        for pol in (:TE,:TM), N in (10,15,25,40,41), nc in (2,3,5,7,9,15)
            nc==15 && N!=15 && continue
            opts = (;Nc=nc,orders=-2:2,incidence=:littrow)
            N==41 && nc!=3 && continue
            gpu = pol===:TE ? GPUGrid.rcwa_TE_grid : GPUGrid.rcwa_TM_grid
            cpu = pol===:TE ? RCWA_MKL.rcwa_TE_grid : RCWA_MKL.rcwa_TM_grid
            selected = GPUGrid._select_eigensolver(:auto,pol,N,nc)
            solvers = [:cpu1,:cpu16,:auto]
            N<=40 && push!(solvers,:jacobi)
            pol===:TE && N<=40 && nc<=9 && push!(solvers,:ipt)
            rungrid(s) = gpu(args...,N;opts...,batch_size=1024,
                workers=s==:cpu16 ? 16 : 1,eigensolver=s in (:cpu1,:cpu16) ? :cpu : s)
            ref = cpu(args...,N;opts...,workers=16)
            chosen = map(Array,rungrid(selected))
            for s in solvers, _ in 1:2
                rungrid(s)
                CUDA.synchronize()
            end
            GC.gc(true)
            times = Dict(s=>Float64[] for s in solvers)
            for round in 1:9, s in shuffle(rng,solvers)
                CUDA.synchronize()
                start = time_ns()
                rungrid(s)
                CUDA.synchronize()
                ms = (time_ns()-start)/1e6
                push!(times[s],ms)
                println(raw,"$pol,$N,$nc,$s,$round,$ms")
            end
            for s in solvers
                r,t = map(Array,rungrid(s))
                er,et = maximum(abs,r-ref[1]),maximum(abs,t-ref[2])
                dj = max(maximum(abs,r-chosen[1]),maximum(abs,t-chosen[2]))
                @assert all(isfinite,(er,et,dj))
                s===:auto && @assert dj == 0
                v = times[s]
                println(summary,join((pol,N,nc,selected,s,median(v),quantile(v,.25),quantile(v,.75),er,et,dj),","))
            end
            foreach(flush,files)
            println((pol,N,nc,selected,round.(median.([times[s] for s in solvers]);digits=2)))
        end
    finally
        foreach(close,files)
    end
end
sweep()
