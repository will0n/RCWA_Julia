# julia --project=apple -t4 benchmarks/apple.jl
using Statistics, Printf
module CPU
include("../rcwa_appl.jl")
end
module GPU
include("../rcwa_metal.jl")
end

function measure(f)
    f()  # compile before timing
    median([@elapsed f() for _ in 1:7])*1000
end

function benchmark()
    params = (1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0)
    waves = collect(range(.68f0,.74f0;length=128))
    angles = fill(.11f0,length(waves))
    N,Nc = 40,5
    workers = min(4,Threads.nthreads())
    println("N=$N, Nc=$Nc, points=$(length(waves)), workers=$workers")
    for (name,cpu,gpu,solvers) in (("TE",CPU.fast_rcwa_TE,GPU.fast_rcwa_TE,(:cpu,:jacobi,:ipt)),
                                   ("TM",CPU.fast_rcwa_TM,GPU.fast_rcwa_TM,(:cpu,:jacobi)))
        single = measure(() -> cpu(Float64.(params)...,.71,.11,N,Nc))
        @printf("%s Accelerate single (Float64)  %8.3f ms\n",name,single)
        # Each Metal propagation checks the device status before returning.
        pointwise = measure() do
            for i in eachindex(waves)
                gpu(params...,waves[i],angles[i],N,Nc)
            end
        end
        @printf("%s Metal pointwise (:cpu)      %8.3f ms\n",name,pointwise)
        for solver in solvers
            t = measure(() -> gpu(params...,waves,angles,N,Nc;eigensolver=solver,workers))
            @printf("%s Metal batch (%-6s)         %8.3f ms\n",name,solver,t)
        end
    end
end
benchmark()
