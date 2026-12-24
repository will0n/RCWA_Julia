# julia --project=. --threads=16 benchmarks/ipt_grid_sweep.jl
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
    ps = collect(Float32,periods)
    angles = asin.(632.8f0 ./ (2f0 .* ps))
    out = mkpath(joinpath(@__DIR__,"results_ipt_grid_sweep"))
    files = [open(joinpath(out,f*".csv"),"w") for f in ("summary","samples","status")]
    summary,raw,status = files
    println(summary,"N,Nc,accepted,solver,median_ms,p25_ms,p75_ms,DR_ref,DT_ref,vs_jacobi")
    println(raw,"N,Nc,solver,round,ms")
    println(status,"N,Nc,period,reason")
    try
        for N in (10,15,25,40), nc in (2,3,5,7,9,15)
            nc==15 && N!=15 && continue
            opts = (;Nc=nc,orders=-2:2,incidence=:littrow)
            ipt = nc<=9
            accepted = -1
            if ipt
                A = GPUGrid.te_scan_matrices(1f0,.3f0,1.457f0,1f0,1f0,632.8f0 ./ ps,angles,N)
                _,_,flags,stats = GPUGrid.SmallTEEigen.ipt_batch(A,2nc+1,N+1-nc:N+1+nc;
                    return_status=true,return_stats=true)
                accepted = count(iszero,flags)
                @assert accepted == count(==(:accepted),stats.reasons)
                for (p,s) in zip(periods,stats.reasons)
                    println(status,"$N,$nc,$p,$s")
                end
            end
            solvers = [:cpu1,:cpu16,:jacobi]
            ipt && push!(solvers,:ipt)
            rungrid(s) = GPUGrid.rcwa_TE_grid(args...,N;opts...,batch_size=1024,
                workers=s==:cpu16 ? 16 : 1,eigensolver=s in (:cpu1,:cpu16) ? :cpu : s)
            ref = RCWA_MKL.rcwa_TE_grid(args...,N;opts...,workers=16)
            jac = map(Array,rungrid(:jacobi))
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
                println(raw,"$N,$nc,$s,$round,$ms")
            end
            for s in solvers
                r,t = map(Array,rungrid(s))
                er,et = maximum(abs,r-ref[1]),maximum(abs,t-ref[2])
                dj = max(maximum(abs,r-jac[1]),maximum(abs,t-jac[2]))
                @assert all(isfinite,(er,et,dj))
                v = times[s]
                println(summary,join((N,nc,accepted,s,median(v),quantile(v,.25),quantile(v,.75),er,et,dj),","))
            end
            foreach(flush,files)
            println((N,nc,accepted,round.(median.([times[s] for s in solvers]);digits=2)))
        end
    finally
        foreach(close,files)
    end
end
sweep()
