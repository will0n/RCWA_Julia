# julia --project=. --threads=1 benchmarks/cuda_littrow_ipt.jl OLD_ROOT
using CUDA, LinearAlgebra, Statistics, Random
length(ARGS)==1 || error("Pass the old snapshot root")
module OldCUDA end
module NewCUDA end
Base.include(OldCUDA,joinpath(abspath(ARGS[1]),"cuda","cuda.jl"))
Base.include(NewCUDA,joinpath(@__DIR__,"..","cuda","cuda.jl"))
include("../test/reference_rcwa.jl")

function main()
    CUDA.functional() || error("CUDA required")
    CUDA.allowscalar(false)
    p,f,d,nr,ng,n1,n2,λ = Float32.((600,.5,500,1.457,1,1,1.457,632.8))
    θ = asin(0.5f0*λ/(n1*p))
    args = (p,f,d,nr,ng,n1,n2,λ,θ,Int32(40),Int32(3))
    models = (OldCUDA.RCWA_CUDA,NewCUDA.RCWA_CUDA)
    jobs = [(version=v,solver=s,run=()->models[v].fast_rcwa_TE(args...;eigensolver=s))
            for v in 1:2 for s in (:jacobi,:ipt)]
    out = joinpath(@__DIR__,"results_cuda_littrow_ipt")
    mkpath(out)
    ref = reference_rcwa(false,args;Nc=3)
    results = [map(Array,j.run()) for j in jobs]
    flags = Vector{Int32}[]
    for model in models
        state = Ref(Int32[])
        function probe(A,k,rows)
            v,w,s = model.SmallTEEigen.ipt(A,k,rows;return_status=true)
            state[] = s
            return v,w
        end
        model.fast_rcwa_TE(args...;eigensolver=probe)
        push!(flags,state[])
    end
    model = last(models)
    open(joinpath(out,"diagnostics.csv"),"w") do io
        println(io,"adaptive,flag,reason")
        for adaptive in (false,true)
            diagnostic = function(A,k,rows)
                v,w,s,stats = model.SmallTEEigen.ipt(A,k,rows;adaptive,return_status=true,return_stats=true)
                println(io,"$adaptive,$(only(s)),$(only(stats.reasons))")
                return v,w
            end
            model.fast_rcwa_TE(args...;eigensolver=diagnostic)
        end
    end
    rng = MersenneTwister(38)
    times = [Float64[] for _ in jobs]
    for j in jobs, _ in 1:5
        j.run()
        CUDA.synchronize()
    end
    GC.gc(true)
    open(joinpath(out,"samples.csv"),"w") do io
        println(io,"version,solver,round,repeat,us")
        for round in 1:31, index in randperm(rng,length(jobs)), repeat in 1:7
            j = jobs[index]
            CUDA.synchronize()
            start = time_ns()
            j.run()
            CUDA.synchronize()
            us = (time_ns()-start)/1000
            push!(times[index],us)
            println(io,"$(j.version),$(j.solver),$round,$repeat,$us")
        end
    end
    delta(a,b) = maximum(maximum(abs,x-y) for (x,y) in zip(a,b))
    open(joinpath(out,"summary.csv"),"w") do io
        println(io,"version,solver,median_us,min_us,ref_error,jacobi_error,energy_error,ipt_flag")
        for (i,j) in enumerate(jobs)
            r = results[i]
            flag = j.solver === :ipt ? only(flags[j.version]) : -1
            line = "$(j.version),$(j.solver),$(median(times[i])),$(minimum(times[i])),$(delta(r,ref)),$(delta(r,results[2*j.version-1])),$(abs(sum(Float64,r[1])+sum(Float64,r[2])-1)),$flag"
            println(io,line)
            println(line)
        end
    end
end
main()
