# julia --project=windows --threads=1 benchmarks/truncation.jl
using LinearAlgebra, Statistics, Random
include("../cpu/mkl.jl")

function solve(a,n,k,pol)
    pol == :TE && return RCWA_MKL.fast_rcwa_TE(a...,n,k)
    RCWA_MKL.fast_rcwa_TM(a...,n,k;factorization=pol)
end
function compare_orders(x,y)
    # Compare by physical order, counting omitted propagating orders as zero.
    maximum(zip(x,y)) do (u,v)
        h = (length(v)-length(u))÷2
        z = zeros(length(v))
        z[h+1:end-h] .= u
        maximum(abs,z-v)
    end
end
function sweep()
    BLAS.set_num_threads(1)
    rng = MersenneTwister(321)
    out = mkpath(joinpath(@__DIR__,"results_external_rcwa"))
    open(joinpath(out,"truncation.csv"),"w") do io
        println(io,"p,f,angle,pol,N,Nc,median_ms,speedup_vs_full,vs_full,vs_120,total_vs_120,energy_error")
        for (p,f) in ((600.,.5),(800.,.3)), angle in (0,10,20,35,:littrow), pol in (:TE,:strict,:li)
            t = angle === :littrow ? asin(632.8/(2p)) : deg2rad(angle)
            a = (p,f,500.,1.457,1.,1.,1.457,632.8,t)
            ref = solve(a,120,120,pol)
            @assert abs(sum(sum,ref)-1)<1e-9
            cases = [(n,n) for n in (5,10,15,25,40,80)]
            append!(cases,[(40,k) for k in (1,2,3,5,7,9,15,25)])
            results = Dict(c=>solve(a,c...,pol) for c in cases)
            times = Dict(c=>Float64[] for c in cases)
            GC.gc(true)
            for _ in 1:9, c in shuffle(rng,cases)
                push!(times[c],1e3*(@elapsed solve(a,c...,pol)))
            end
            for (n,k) in cases
                x = results[n,k]
                ms = median(times[n,k])
                vals = (ms,median(times[n,n])/ms,compare_orders(x,results[n,n]),compare_orders(x,ref),
                        maximum(abs.(sum.(x).-sum.(ref))),abs(sum(sum,x)-1))
                @assert all(isfinite,vals)
                println(io,join((p,f,angle,pol,n,k,vals...),","))
            end
            flush(io)
        end
    end
end
sweep()
