# Follow-up for the high-variance TM direct_p case. One process per route.
using LinearAlgebra, Metal, Statistics
const route=ARGS[1]
if route in ("A","B")
    include(joinpath(route=="A" ? abspath(ARGS[2]) : dirname(@__DIR__),"rcwa_metal.jl"))
    const api=RCWA_Metal
else
    using AppleAccelerate, SimpleRCWA1D
    const api=route=="C" ? backend(:metal) : RCWA_Metal
end
BLAS.set_num_threads(1)
const args=Float32.((600,.5,500,1.457,1,1,1.457,632.8,asin(632.8/1200)))
function trial()
    api.fast_rcwa_TM(args...,40,9;factorization=:direct_p,eigensolver=:cpu)
    Metal.synchronize()
end
function probe(io)
    println(io,"block,round,us,bytes,gctime_s")
    for b in 1:7
        GC.gc()
        for _ in 1:5
            trial()
        end
        for i in 1:101
            Metal.synchronize()
            t=@timed trial()
            println(io,join((b,i,t.time*1e6,t.bytes,t.gctime),","))
        end
    end
end
open(probe,joinpath(@__DIR__,"results_apple_package",route*"_probe.csv"),"w")
