# Isolate eigensolvers using the same assembled GPU matrices as the grid sweep.
using CUDA, LinearAlgebra, Statistics, Random
include("../cuda/cuda.jl")
function modes_sweep()
    CUDA.allowscalar(false)
    BLAS.set_num_threads(1)
    rng = MersenneTwister(719)
    ps = collect(Float32,604:4:1000)
    angles = asin.(632.8f0 ./ (2f0 .* ps))
    out = mkpath(joinpath(@__DIR__,"results_ipt_grid_sweep"))
    open(joinpath(out,"modes.csv"),"w") do io
        println(io,"N,Nc,solver,median_ms,p25_ms,p75_ms")
        for N in (10,15,25,40), nc in (2,3,5,7,9)
            A = RCWA_CUDA.te_scan_matrices(1f0,.3f0,1.457f0,1f0,1f0,632.8f0 ./ ps,angles,N)
            solvers = [:cpu1,:cpu16,:jacobi,:ipt]
            solve(s) = RCWA_CUDA.te_scan_modes(A,nc;workers=s==:cpu16 ? 16 : 1,
                backend=s in (:cpu1,:cpu16) ? :cpu : s)
            for s in solvers, _ in 1:3
                solve(s)
                CUDA.synchronize()
            end
            times = Dict(s=>Float64[] for s in solvers)
            for _ in 1:15, s in shuffle(rng,solvers)
                CUDA.synchronize()
                t = time_ns()
                solve(s)
                CUDA.synchronize()
                push!(times[s],(time_ns()-t)/1e6)
            end
            for s in solvers
                v = times[s]
                println(io,join((N,nc,s,median(v),quantile(v,.25),quantile(v,.75)),","))
            end
            flush(io)
        end
    end
end
modes_sweep()
