# julia --project=windows --threads=1 benchmarks/external_angles.jl
include("external_rcwa.jl")

function angle_sweep()
    BLAS.set_num_threads(1)
    rng = MersenneTwister(412)
    out = mkpath(joinpath(@__DIR__, "results_external_rcwa"))
    open(joinpath(out,"angles.csv"),"w") do io
        println(io,"p,f,N,angle_deg,pol,etm_ms,mkl_ms,speedup,R_etm,T_etm,R_mkl,T_mkl,max_abs_diff")
        for (p,f) in ((600.,.5),(800.,.3)), N in (15,40),
            deg in (0.,10.,20.,35.), tm in (false,true)
            a = (p,f,500.,1.457,1.,1.,1.457,632.8,deg2rad(deg),N)
            jobs = (() -> external(a,tm,false,R.etm_reftra),
                    () -> local_rt(a,tm,false,:strict,:cpu))
            ref,local_result = map(fn -> fn(),jobs)
            err = maximum(abs.(ref .- local_result))
            @assert err < 1e-10
            @assert all(rt -> abs(sum(rt)-1) < 1e-10, (ref,local_result))
            times = [Float64[],Float64[]]
            for _ in 1:9, j in randperm(rng,2)
                fn = jobs[j]
                push!(times[j],1e3*(@elapsed fn()))
            end
            u,v = median.(times)
            println(io,join((p,f,N,deg,tm ? "TM" : "TE",u,v,u/v,
                             ref...,local_result...,err),","))
        end
    end
end

angle_sweep()
