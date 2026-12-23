# julia --project=apple -t4 benchmarks/apple_precision.jl
using Statistics
include("../rcwa_appl.jl")

# Hold geometry, propagation, workers and input rounding fixed. Alternate
# execution order to limit thermal drift. Only the eigen stage differs.
function compare_precision(io,pol,N,Nc,B)
    p = (1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0)
    grid = collect(range(.68f0,.74f0;length=512))
    w = B == 1 ? grid[256:256] : grid[round.(Int,range(1,512;length=B))]
    a = fill(.11f0,B)
    nt = min(4,Threads.nthreads())
    factor = pol === :TE ? nothing : :li
    run(refine) = _appl_scan(p...,w,a,N,Nc,nt,factor,refine)
    ref = _appl_scan(Float64.(p)...,Float64.(w),Float64.(a),N,Nc,nt,factor)
    error64(result) = maximum(maximum(abs,x-y) for (x,y) in zip(result,ref))
    errors = map(flag->error64(run(flag)),(false,true))
    times = (Float64[],Float64[])
    reps = max(1,cld(32,B))
    for trial in 1:11
        for flag in (isodd(trial) ? (false,true) : (true,false))
            elapsed = @elapsed for _ in 1:reps
                run(flag)
            end
            push!(times[1+flag],1000elapsed/reps)
        end
    end
    ms = median.(times)
    println(io,join((pol,N,Nc,B,ms...,errors...,ms[2]/ms[1],errors[1]/errors[2]),','))
    flush(io)
end

open(joinpath(@__DIR__,"apple_precision.csv"),"w") do io
    println(io,"pol,N,Nc,points,old_ms,new_ms,old_max_abs,new_max_abs,time_ratio,error_reduction")
    for pol in (:TE,:TM), N in (8,20,40), Nc in unique([2,5,8,N])
        for B in (1,8,32,128,512)
            B == 512 && Nc != 5 && continue
            compare_precision(io,pol,N,Nc,B)
        end
    end
end
