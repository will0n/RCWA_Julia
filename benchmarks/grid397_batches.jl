# Compare propagation alone on identical device modes.
using CUDA, LinearAlgebra, Statistics, Random
include("../cuda/cuda.jl")
const G = RCWA_CUDA
function sweep()
    BLAS.set_num_threads(1)
    CUDA.allowscalar(false)
    ps,ds = collect(Float32,604:1000),collect(Float32,304:700)
    wave = 632.8f0
    angles = asin.(wave ./ (2f0 .* ps))
    A = G.te_scan_matrices(1f0,.3f0,1.457f0,1f0,1f0,wave ./ ps,angles,40)
    rng = MersenneTwister(397)
    dir = mkpath(joinpath(@__DIR__,"results_grid397"))
    open(joinpath(dir,"batches.csv"),"w") do io
        println(io,"pol,Nc,batch,median_ms,p25_ms,p75_ms")
        for nc in (3,0,5,9,15), pol in (:TE,:TM)
            l,W,ew = pol === :TE ? (G.te_scan_modes(A,nc)...,nothing) :
                G.tm_scan_modes(ps,.3f0,1.457f0,1f0,1f0,fill(wave,length(ps)),angles,40,nc)
            orders = collect(-min(nc,2):min(nc,2))
            cap = Val(nc<=5 ? 22 : nc<=9 ? 38 : 62)
            prop(b) = G._tiled_grid(ps,ds,1f0,1.457f0,wave,angles,l,W,ew,orders,b,cap)
            batches = [1024,4096,8192,16384,32768,65536]
            times = Dict(b=>Float64[] for b in batches)
            ref = map(Array,prop(1024))
            for b in batches
                @assert map(Array,prop(b)) == ref
            end
            for _ in 1:5, b in shuffle(rng,batches)
                CUDA.synchronize()
                t = time_ns()
                prop(b)
                CUDA.synchronize()
                push!(times[b],(time_ns()-t)/1e6)
            end
            for b in batches
                v = times[b]
                println(io,join((pol,nc,b,median(v),quantile(v,.25),quantile(v,.75)),","))
            end
            flush(io)
        end
    end
end
sweep()
