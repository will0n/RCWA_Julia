using LinearAlgebra, Statistics, Metal, Random
module Old end
Base.include(Old,joinpath(abspath(ARGS[1]),"apple/metal.jl"))
include("../apple/metal.jl")
const G=RCWA_Metal
const OUT=mkpath(joinpath(@__DIR__,"results_apple_pr8"))
const rng=MersenneTwister(397)
BLAS.set_num_threads(1)
function sweep(io,nc)
    ps,ds=collect(Float32,604:1000),collect(Float32,304:700)
    w=632.8f0
    angles=asin.(w ./ (2f0 .* ps))
    A=G.te_scan_matrices(1f0,.3f0,1.457f0,1f0,1f0,w ./ ps,angles,40)
    l,W=G.te_scan_modes(A,nc;workers=Threads.nthreads())
    orders=collect(-min(nc,2):min(nc,2))
    args=(ps,ds,1f0,1.457f0,w,angles,40,nc,l,W,nothing,orders)
    prop(b)=b==0 ? Old.RCWA_Metal._grid_propagate(args...,1024) : G._grid_propagate(args...,b)
    # At 16 the augmented matrix needs 35 KiB per system.
    bs=[0;[2^i for i in 8:(nc==16 ? 11 : 16)]]
    ref=map(Array,prop(0))
    for b in bs
        v=map(Array,prop(b))
        @assert all(isfinite,v[1]) && all(isfinite,v[2])
        @assert maximum(map((x,y)->maximum(abs,x-y),v,ref))<3e-5
    end
    times=zeros(9,length(bs))
    for r in 1:9,j in randperm(rng,length(bs))
        Metal.synchronize()
        t=time_ns()
        prop(bs[j])
        Metal.synchronize()
        times[r,j]=(time_ns()-t)/1e6
        println(io,join((nc,bs[j],r,times[r,j]),","))
    end
    println(nc," ",round.(median(times;dims=1);digits=2))
    flush(io);flush(stdout)
end
open(joinpath(OUT,"batches.csv"),"w") do io
    println(io,"Nc,batch_zero_is_old1024,round,ms")
    for nc in (3,0,1,2,4,5,7,9,12,15,16)
        sweep(io,nc)
    end
end
