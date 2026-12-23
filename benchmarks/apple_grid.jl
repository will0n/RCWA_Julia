# macOS: julia --project=apple --threads=16 benchmarks/apple_grid.jl [--quick]
# The core below accepts injected adapters and can be included on any platform.
using LinearAlgebra, Statistics, Random, TOML, SHA

function apple_grid_adapter(mod,::Type{T};device=false,synchronize=()->nothing) where T
    function scalar(pol,p,d,theta)
        fn=getfield(mod,pol===:TE ? :rcwa_TE : :rcwa_TM)
        args=(T(p),T(.3),T(d),T(1.457),T(1),T(1),T(1.457),T(632.8),T(theta),15)
        if pol===:TM
            return fn(args...;factorization=:li, (device ? (;eigensolver=:cpu) : (;))...)
        end
        fn(args...)
    end
    function grid(pol,ps,ds,solver=:cpu)
        fn=getfield(mod,pol===:TE ? :rcwa_TE_grid : :rcwa_TM_grid)
        kw=pol===:TM ? (;factorization=:li) : (;)
        fn(T.(ps),T.(ds),T(.3),T(1.457),T(1),T(1),T(1.457),T(632.8),15;
           incidence=:littrow,orders=-2:2,workers=min(16,Threads.nthreads()),
           batch_size=1024,eigensolver=solver,kw...)
    end
    (;scalar,grid,synchronize,T,device)
end

function apple_scalar_grid(adapter,pol,ps,ds)
    T=adapter.T
    angle(p)=asin(T(632.8)/(T(2)*T(p))) # n1=1, positive first-order Littrow
    rows=14:18 # N+1+(-2:2), N=15
    if adapter.device
        # Keep the outputs on the same device as the grid implementation.
        r,t=adapter.scalar(pol,ps[1],ds[1],angle(ps[1]))
        R=similar(r,T,length(ps),length(ds),5); D=similar(R)
        view(R,1,1,:) .= view(r,rows); view(D,1,1,:) .= view(t,rows)
        for i in eachindex(ps), j in eachindex(ds)
            i==1 && j==1 && continue
            r,t=adapter.scalar(pol,ps[i],ds[j],angle(ps[i]))
            view(R,i,j,:) .= view(r,rows); view(D,i,j,:) .= view(t,rows)
        end
        return R,D
    end
    R=Array{T}(undef,length(ps),length(ds),5); D=similar(R)
    # Periods are independent. Each task owns the scalar solver's work arrays.
    tasks=min(16,Threads.nthreads(),length(ps))
    @sync for task in 1:tasks
        chunk=(fld((task-1)*length(ps),tasks)+1):fld(task*length(ps),tasks)
        let chunk=chunk
            Threads.@spawn for i in chunk, j in eachindex(ds)
                # Keep each result private to this task, including the scalar buffers.
                local ri,ti = adapter.scalar(pol,ps[i],ds[j],angle(ps[i]))
                R[i,j,:] .= view(ri,rows); D[i,j,:] .= view(ti,rows)
            end
        end
    end
    R,D
end

function apple_grid_core(cpu,gpu;quick=false,out=quick ? mktempdir(;cleanup=false) : joinpath(@__DIR__,"results_apple_grid"),
                         environment=Dict{String,Any}())
    BLAS.set_num_threads(1)
    mkpath(out)
    ps=quick ? collect(range(604,1000;length=8)) : collect(604:4:1000)
    ds=quick ? collect(range(304,700;length=8)) : collect(304:4:700)
    ids=round.(Int,range(1,length(ps);length=min(10,length(ps))))
    sps,sds=ps[ids],ds[ids]
    rng=MersenneTwister(7215)
    env=merge(Dict{String,Any}("julia"=>string(VERSION),"blas"=>string(BLAS.get_config()),
        "blas_threads"=>BLAS.get_num_threads(),"threads"=>Threads.nthreads(),"workers"=>min(16,Threads.nthreads()),
        "cpu"=>Sys.CPU_NAME,"batch_size"=>1024,"factorization"=>"li","samples"=>quick ? 2 : 5,
        "metal_scalar_full_samples"=>quick ? 1 : 3,"quick"=>quick,"N"=>15,"orders"=>collect(-2:2),"incidence"=>"littrow",
        "parameters"=>"f=.3 nr=1.457 ng=n1=1 n2=1.457 wavelength=632.8",
        "periods"=>string(ps),"depths"=>string(ds),"sample_indices"=>ids,
        "timing"=>"Wall microseconds, synchronized device outputs, randomized interleaving. Scalar Metal outputs remain on device. Full scalar Metal warms on subset only.",
        "accuracy"=>"Selected-order maximum absolute difference per grid point. Full results compared to CPU scalar; Metal subset compared to Metal scalar."),environment)
    open(joinpath(out,"environment.toml"),"w") do io
        TOML.print(io,env)
    end
    raw,summary,accuracy=[open(joinpath(out,f),"w") for f in ("samples.csv","summary.csv","accuracy.csv")]
    physics=open(joinpath(out,"physics.csv"),"w")
    println(physics,"pol,method,DT0_min,DT0_max,max_energy_error")
    function checkphysics(pol,name,result)
        # For these indices and periods, |m-1/2| ≥ 2.5 is evanescent
        # on both sides, so -2:2 contains all propagating orders.
        r,t=map(x->Float64.(Array(x)),result)
        energy=maximum(abs,sum(r+t;dims=3) .- 1)
        lo,hi=extrema(view(t,:,:,3))
        println(physics,"$pol,$name,$lo,$hi,$energy")
        flush(physics)
    end
    println(raw,"pol,scope,method,sample,us")
    println(summary,"pol,scope,method,median_us,p10_us,p90_us")
    println(accuracy,"pol,scope,method,reference,period,depth,DR_max_abs,DT_max_abs")
    function record(pol,scope,jobs;warm=2)
        sync = scope == "cpu_full" ? cpu.synchronize : gpu.synchronize
        println("Starting $pol $scope");flush(stdout)
        for (name,fn,count) in jobs
            for _ in 1:warm
                fn();sync()
            end
        end
        times=[Float64[] for _ in jobs]; results=Dict{String,Any}()
        for sample in 1:maximum(j[3] for j in jobs), j in randperm(rng,length(jobs))
            name,fn,count=jobs[j]
            sample<=count || continue
            GC.gc(false);sync()
            t=time_ns();value=fn();sync()
            us=(time_ns()-t)/1000
            results[name]=value
            push!(times[j],us)
            println("$pol $scope $name $sample/$count: $us us");flush(stdout)
        end
        for (j,(name,_,_)) in enumerate(jobs)
            t=times[j]
            for (i,v) in enumerate(t)
                println(raw,"$pol,$scope,$name,$i,$v")
            end
            println(summary,"$pol,$scope,$name,$(median(t)),$(quantile(t,.1)),$(quantile(t,.9))")
        end
        flush(raw);flush(summary)
        results
    end
    function compare(pol,scope,name,refname,result,reference,pp,dd)
        r,t=Float64.(Array(result[1])),Float64.(Array(result[2]))
        rr,tt=Float64.(Array(reference[1])),Float64.(Array(reference[2]))
        size(r)==size(t)==size(rr)==size(tt)==(length(pp),length(dd),5) ||
            error("Unexpected grid shape")
        all(a->all(isfinite,a),(r,t,rr,tt)) || error("Nonfinite efficiencies for $pol $name")
        wr,wt=0.0,0.0
        for i in eachindex(pp),j in eachindex(dd)
            dr=maximum(abs.(r[i,j,:]-rr[i,j,:]))
            dt=maximum(abs.(t[i,j,:]-tt[i,j,:]))
            wr=max(wr,dr);wt=max(wt,dt)
            println(accuracy,"$pol,$scope,$name,$refname,$(pp[i]),$(dd[j]),$dr,$dt")
        end
        flush(accuracy)
        if name=="cpu_grid" && max(wr,wt)>1e-7
            error("Float64 scalar/grid mismatch for $pol: DR=$wr DT=$wt")
        end
        println("$pol $scope $name vs $refname DR=$wr DT=$wt");flush(stdout)
    end
    try
        count=quick ? 2 : 5
        oldcount=quick ? 1 : 3
        for pol in (:TE,:TM)
            cpu_scalar=()->apple_scalar_grid(cpu,pol,ps,ds)
            cpu_grid=()->cpu.grid(pol,ps,ds,:cpu)
            cr=record(pol,"cpu_full",[("scalar",cpu_scalar,count),("grid",cpu_grid,count)])
            for name in ("scalar","grid")
                checkphysics(pol,"cpu_"*name,cr[name])
            end
            compare(pol,"full","cpu_grid","cpu_scalar",cr["grid"],cr["scalar"],ps,ds)
            sr=record(pol,"metal_sample",[
                ("scalar",()->apple_scalar_grid(gpu,pol,sps,sds),count),
                ("grid_cpu",()->gpu.grid(pol,sps,sds,:cpu),count),
                ("grid_jacobi",()->gpu.grid(pol,sps,sds,:jacobi),count)])
            for name in ("grid_cpu","grid_jacobi")
                compare(pol,"sample",name,"metal_scalar",sr[name],sr["scalar"],sps,sds)
            end
            # Warm only the new full-grid methods here.
            jobs=[("scalar",()->apple_scalar_grid(gpu,pol,ps,ds),oldcount),
                  ("grid_cpu",()->gpu.grid(pol,ps,ds,:cpu),count),
                  ("grid_jacobi",()->gpu.grid(pol,ps,ds,:jacobi),count)]
            # Preserve full scalar timing count without extra full sweeps.
            for (_,fn,_) in jobs[2:end], _ in 1:(quick ? 1 : 2)
                fn();gpu.synchronize()
            end
            gr=record(pol,"metal_full",jobs;warm=0)
            for name in ("scalar","grid_cpu","grid_jacobi")
                checkphysics(pol,"metal_"*name,gr[name])
                compare(pol,"full","metal_"*name,"cpu_scalar",gr[name],cr["scalar"],ps,ds)
                name=="scalar" || compare(pol,"full",name,"metal_scalar",gr[name],gr["scalar"],ps,ds)
            end
        end
    finally
        close(raw);close(summary);close(accuracy);close(physics)
    end
    println("Results: $out")
end

function apple_grid_main()
    Sys.isapple() || error("Metal execution requires macOS. Include this file and call apple_grid_core with adapters to test the core.")
    Metal.functional() || error("A functional Metal device is required")
    Metal.allowscalar(false)
    root=dirname(@__DIR__)
    cm,gm=Module(:AppleGridCPU),Module(:AppleGridMetal)
    Base.include(cm,joinpath(root,"rcwa_appl.jl"))
    Base.include(gm,joinpath(root,"rcwa_metal.jl"))
    cpu=apple_grid_adapter(cm,Float64)
    gpu=apple_grid_adapter(gm,Float32;device=true,synchronize=Metal.synchronize)
    env=Dict("platform"=>string(Sys.KERNEL),"metal"=>string(pkgversion(Metal)),
        "sha256"=>Dict(f=>bytes2hex(sha256(read(joinpath(root,f)))) for f in
            ("rcwa_appl.jl","rcwa_metal.jl","common/grid.jl","cpu/grid.jl",
             "common/device_grid.jl","common/tm_geometry.jl","apple/propagation.jl",
             "apple/cpu_scan.jl","apple/eigen.jl","benchmarks/apple_grid.jl")))
    Base.invokelatest(apple_grid_core,cpu,gpu;quick="--quick" in ARGS,environment=env)
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    Sys.isapple() || error("Run this benchmark on macOS")
    using Metal
    apple_grid_main()
end
