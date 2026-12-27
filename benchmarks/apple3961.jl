include("cpu_grid3961.jl")
function measure()
    pool=Threads.nthreads(:default)
    initial=BLAS.get_num_threads()
    auto=OLD ? 1 : API._cpu_grid_workers(3961,3961,40,3)
    open(joinpath(OUT,ARGS[2]*"_process.csv"),"w") do meta
        println(meta,"default_tasks,peak_rss_bytes")
        flush(meta)
    end
    open(joinpath(OUT,ARGS[2]*".csv"),"w") do io
        println(io,"version,pol,case,workers_arg_zero_is_default,pool,blas,round,seconds,allocated_bytes,gc_seconds,DR_delta,DT_delta")
        for pol in (:TE,:TM)
            BLAS.set_num_threads(initial)
            for w in (0,1,pool)
                solve(pol,64,64,w)
            end
            trial(io,pol,:default,0,1)
            BLAS.set_num_threads(1)
            for w in (OLD ? [pool] : unique(filter(<=(pool),[0,14,10,12,8,4,2,1,pool])))
                trial(io,pol,w==0 ? :auto_blas1 : :fixed,w,1)
            end
            println("auto=",auto," peak=",Sys.maxrss())
        end
    end
    open(joinpath(OUT,ARGS[2]*"_process.csv"),"a") do meta
        println(meta,"$auto,$(Sys.maxrss())")
    end
end
measure()
