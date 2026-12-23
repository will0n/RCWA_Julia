# Measure only the fused kernel for one 1024-point propagation batch.
using CUDA, Statistics, Random, LinearAlgebra
include("../cuda/cuda.jl")
const C = RCWA_CUDA
function tune(io,nc,::Val{CAP}) where CAP
    k,m = 2nc+1,1024
    p,d = Float32.(604:4:1000),Float32.(304:4:700)
    wave = 632.8f0
    theta = asin.(wave ./ (2 .* p))
    A = C.te_scan_matrices(1f0,.3f0,1.457f0,1f0,1f0,wave ./ p,theta,15)
    l,W = C.te_scan_modes(A,nc;backend=:jacobi)
    q,x,y1,y2 = ntuple(_->CuMatrix{ComplexF32}(undef,k,m),4)
    r,t = CUDA.zeros(Float32,k,m),CUDA.zeros(Float32,k,m)
    info,norms = CUDA.zeros(Int32,m),CUDA.zeros(Float32,m)
    @cuda threads=128 blocks=cld(k*m,128) C.te_factors_kernel!(q,x,y1,y2,norms,l,wave,
        CuArray(theta),CuArray(p),CuArray(d),1f0,1.457f0,Val(false),0)
    function run(nt)
        @cuda threads=nt blocks=m C._tiled_boundary!(r,t,info,W,W,q,x,y1,y2,norms,0,Val(CAP))
        CUDA.synchronize()
    end
    choices = [64,96,128,160,192,256,320,384,512]
    times = Dict(nt=>Float64[] for nt in choices)
    run(128)
    ref = Array(t),Array(r)
    for nt in choices
        run(nt)
        @assert all(iszero,Array(info)) && ref==(Array(t),Array(r))
    end
    rng = MersenneTwister(673)
    for _ in 1:31, nt in shuffle(rng,choices)
        start = time_ns()
        run(nt)
        push!(times[nt],(time_ns()-start)/1000)
    end
    for nt in choices
        v = times[nt]
        line = join((nc,nt,median(v),quantile(v,.1),quantile(v,.9)),",")
        println(io,line)
        println(line)
    end
end
BLAS.set_num_threads(1)
out = joinpath(@__DIR__,"results_cuda_grid")
mkpath(out)
open(joinpath(out,"threads.csv"),"w") do io
    println(io,"Nc,threads,median_us,p10_us,p90_us")
    for nc in (5,9,15)
        tune(io,nc,Val(4nc+2))
    end
end
