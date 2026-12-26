# Full-grid control. Use the same precision, orders and solver for each pair.
using LinearAlgebra, Metal, Statistics, Random
module Old end
module New end
for (m,dir) in ((Old,abspath(ARGS[1])),(New,dirname(@__DIR__))), f in ("rcwa_appl.jl","rcwa_metal.jl")
    Base.include(m,joinpath(dir,f))
end
BLAS.set_num_threads(1)
const OUT=mkpath(joinpath(@__DIR__,"results_apple_standalone_modes"))
function job(m,pol,solver,c)
    cpu=solver==:appl
    api=cpu ? m.RCWA_Appl : m.RCWA_Metal
    fn=getfield(api,Symbol("rcwa_",pol,"_grid"))
    T=cpu ? Float64 : Float32
    args=(T.(604:4:1000),T.(304:4:700),T(.3),T(1.457),one(T),one(T),T(1.457),T(632.8),15)
    kw=pol==:TE ? (;) : (;factorization=:li)
    ()->fn(args...;Nc=c,incidence=:littrow,orders=-2:2,workers=Threads.nthreads(),
           eigensolver=cpu ? :cpu : solver,batch_size=1024,kw...)
end
function compare(io)
    rng=MersenneTwister(711)
    println(io,"pol,Nc,solver,round,old_ms,new_ms,DR_diff,DT_diff")
    for p in (:TE,:TM), (s,c) in ((:appl,15),(:cpu,15),(:jacobi,15),(:ipt,5))
        s==:ipt && p==:TM && continue
        jobs=[job(m,p,s,c) for m in (Old,New)]
        for fn in jobs,_ in 1:3
            fn();Metal.synchronize()
        end
        times=zeros(11,2)
        for i in 1:11,j in randperm(rng,2)
            fn=jobs[j]
            Metal.synchronize()
            t=time_ns();fn();s==:appl || Metal.synchronize()
            times[i,j]=(time_ns()-t)/1e6
        end
        a,b=[map(Array,fn()) for fn in jobs]
        dr,dt=map((x,y)->maximum(abs,x-y),a,b)
        @assert max(dr,dt)<=(s==:appl ? 1e-7 : 3e-5)
        for i in 1:11
            println(io,join((p,c,s,i,times[i,:]...,dr,dt),","))
        end
        flush(io)
        println(p,s,median(times;dims=1),dr," ",dt)
    end
end
open(compare,joinpath(OUT,"grid.csv"),"w")
