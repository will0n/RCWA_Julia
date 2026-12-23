# Isolate short MKL calls from GPU context and per-call timing noise.
using LinearAlgebra, Statistics, Random
module Before end
module After end
Base.include(Before,joinpath(abspath(only(ARGS)), "rcwa_MKL.jl"))
Base.include(After,joinpath(@__DIR__, "..", "rcwa_MKL.jl"))
BLAS.set_num_threads(1)

function repeated(fn, args, kw)
    t = time_ns()
    for _ in 1:100
        fn(args...; kw...)
    end
    return (time_ns()-t)/100_000
end

function main()
    rng = MersenneTwister(995)
    out = joinpath(@__DIR__,"results_layout_confirm")
    mkpath(out)
    open(joinpath(out,"mkl_repeat.csv"),"w") do io
        println(io,"method,version,sample,us")
        for (name,fn,orders,kw) in (("TM_strict",:rcwa_TM,(15,),(;factorization=:strict)),
                                    ("TM_default",:fast_rcwa_TM,(40,5),(;)),
                                    ("TE_default",:fast_rcwa_TE,(40,9),(;)))
            args = (1.,.37,.21,1.65,1.1,1.,1.2,.71,.11,orders...)
            funcs = (getfield(Before,fn),getfield(After.RCWA_MKL,fn))
            times = [Float64[],Float64[]]
            for f in funcs
                repeated(f,args,kw)
            end
            for s in 1:21, j in randperm(rng,2)
                GC.gc(false)
                us = repeated(funcs[j],args,kw)
                push!(times[j],us)
                println(io,"$name,$(j==1 ? "old" : "new"),$s,$us")
            end
            println(name," | ",median.(times))
        end
    end
end
main()
