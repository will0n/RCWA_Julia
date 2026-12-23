# julia --project=. --threads=16 benchmarks/grid.jl PATH_TO_EXTRACTED_aab516c
using CUDA, LinearAlgebra, Statistics, Random, TOML, SHA

const ROOT=dirname(@__DIR__)
module ScalarMKL end
module GridMKL end
module ScalarCUDA end
module GridCUDA end
const BASE=abspath(only(ARGS)) # extracted git archive of aab516c
for (mod,root,file) in ((ScalarMKL,BASE,"rcwa_MKL.jl"),(GridMKL,ROOT,"rcwa_MKL.jl"),
                   (ScalarCUDA,BASE,"rcwa_CUDA.jl"),(GridCUDA,ROOT,"rcwa_CUDA.jl"))
    Base.include(mod,joinpath(root,file))
end

function grid_bench()
    Threads.nthreads() >= 16 || error("Launch with --threads=16")
    CUDA.functional() || error("A functional CUDA device is required")
    CUDA.allowscalar(false)
    BLAS.set_num_threads(1)
    out=joinpath(@__DIR__,"results_grid")
    mkpath(out)
    periods=collect(604:4:1000); depths=collect(304:4:700)
    sampleidx=round.(Int,range(1,100;length=10))
    orders=-2:2; N=15
    open(joinpath(out,"environment.toml"),"w") do io
        TOML.print(io,Dict("julia"=>string(VERSION),"cuda"=>string(pkgversion(CUDA)),
            "gpu"=>CUDA.name(CUDA.device()),"blas"=>string(BLAS.get_config()),
            "threads"=>Threads.nthreads(),"blas_threads"=>1,"workers"=>16,
            "periods"=>"604:4:1000","depths"=>"304:4:700","orders"=>collect(orders),
            "sample_indices"=>sampleidx,"N"=>N,"incidence"=>"littrow",
            "parameters"=>"f=.3 nr=1.457 ng=n1=1 n2=1.457 wavelength=632.8",
            "warmups"=>2,"samples"=>5,
            "timing"=>"Interleaved wall microseconds including assembly, modes and propagation. CUDA synchronized. MKL scalar loops parallelize periods. CUDA scalar uses a 10x10 uniform subset and three timed full sweeps after warmup. Baseline aab516c.",
            "accuracy"=>"Maximum absolute DR/DT differences over selected orders per period/depth. full vs MKL scalar; sample and full_cuda vs CUDA scalar.",
            "sha256"=>Dict(f=>bytes2hex(sha256(read(joinpath(ROOT,f)))) for f in
                ("rcwa_MKL.jl","rcwa_CUDA.jl","common/grid.jl","common/cpu_grid.jl","common/device_grid.jl","common/tm_geometry.jl","experimental/te_scan.jl","te_propagation_kernels.jl","benchmarks/grid.jl"))))
    end
    raw,summary,accuracy=[open(joinpath(out,f),"w") for f in
                          ("samples.csv","summary.csv","accuracy.csv")]
    println(raw,"pol,backend,scope,method,sample,us")
    println(summary,"pol,backend,scope,method,median_us,p10_us,p90_us")
    println(accuracy,"pol,scope,method,period,depth,DR_max_abs,DT_max_abs")
    rng=MersenneTwister(1015)
    function record(pol,backend,scope,jobs)
        println("Warming $pol $backend $scope");flush(stdout)
        for (_,fn) in jobs, _ in 1:2
            fn();backend=="CUDA" && CUDA.synchronize()
        end
        times=[Float64[] for _ in jobs]
        results=Vector{Any}(undef,length(jobs))
        for sample in 1:5, j in randperm(rng,length(jobs))
            GC.gc(false);CUDA.synchronize()
            t=time_ns()
            results[j]=jobs[j][2]();backend=="CUDA" && CUDA.synchronize()
            us=(time_ns()-t)/1000
            push!(times[j],us)
            println("$pol $backend $scope $(jobs[j][1]) sample $sample: $us us")
            flush(stdout)
        end
        for (j,(name,_)) in enumerate(jobs)
            t=times[j]
            for (i,v) in enumerate(t)
                println(raw,"$pol,$backend,$scope,$name,$i,$v")
            end
            println(summary,"$pol,$backend,$scope,$name,$(median(t)),$(quantile(t,.1)),$(quantile(t,.9))")
        end
        flush(raw);flush(summary)
        results
    end
    function scalar_mkl(fn,ps,ds)
        R=Array{Float64}(undef,length(ps),length(ds),length(orders))
        T=similar(R)
        idx=(N+1+first(orders)):(N+1+last(orders))
        Threads.@threads :static for i in eachindex(ps)
            p=Float64(ps[i]); f=.3; nr=1.457; ng=1.0; n1=1.0; n2=1.457; wl=632.8
            theta=asin(wl/(2*n1*p))
            for j in eachindex(ds)
                r,t=fn(p,f,Float64(ds[j]),nr,ng,n1,n2,wl,theta,N)
                R[i,j,:] .= view(r,idx); T[i,j,:] .= view(t,idx)
            end
        end
        R,T
    end
    function scalar_cuda(fn,ps,ds)
        R=CUDA.zeros(Float32,length(ps),length(ds),length(orders))
        T=similar(R)
        idx=(N+1+first(orders)):(N+1+last(orders))
        for i in eachindex(ps), j in eachindex(ds)
            p=Float32(ps[i]); wl=632.8f0; n1=1f0
            theta=asin(wl/(2f0*n1*p))
            r,t=fn(p,.3f0,Float32(ds[j]),1.457f0,1f0,n1,1.457f0,wl,theta,N)
            view(R,i,j,:) .= view(r,idx)
            view(T,i,j,:) .= view(t,idx)
        end
        R,T
    end
    function grid(fn,ps,ds;solver=nothing)
        if isnothing(solver)
            fn(Float64.(ps),Float64.(ds),.3,1.457,1.0,1.0,1.457,632.8,N;
               incidence=:littrow,orders=orders,workers=16)
        else
            fn(Float32.(ps),Float32.(ds),.3f0,1.457f0,1f0,1f0,1.457f0,632.8f0,N;
               incidence=:littrow,orders=orders,workers=16,eigensolver=solver)
        end
    end
    function compare(pol,scope,name,result,reference,ps,ds)
        r,t=Float64.(Array(result[1])),Float64.(Array(result[2]))
        rr,tt=Float64.(Array(reference[1])),Float64.(Array(reference[2]))
        size(r)==size(rr)==(length(ps),length(ds),length(orders)) ||
            error("Unexpected grid layout $(size(r))")
        size(t)==size(tt)==size(r) || error("Unexpected transmission layout")
        worst_r=0.0; worst_t=0.0
        for i in eachindex(ps), j in eachindex(ds)
            dr=maximum(abs.(r[i,j,:]-rr[i,j,:]))
            dt=maximum(abs.(t[i,j,:]-tt[i,j,:]))
            worst_r=max(worst_r,dr);worst_t=max(worst_t,dt)
            println(accuracy,"$pol,$scope,$name,$(ps[i]),$(ds[j]),$dr,$dt")
        end
        flush(accuracy)
        println("$pol $scope $name maximum differences: DR=$worst_r DT=$worst_t")
        flush(stdout)
    end
    try
        for tm in (false,true)
            pol=tm ? "TM" : "TE"
            scalarname=tm ? :rcwa_TM : :rcwa_TE
            gridname=tm ? :rcwa_TM_grid : :rcwa_TE_grid
            sm=getfield(ScalarMKL,scalarname); gm=getfield(GridMKL,gridname)
            sc=getfield(ScalarCUDA,scalarname); gc=getfield(GridCUDA,gridname)
            # Same full eigenproblem and selected output orders in both APIs.
            mresults=record(pol,"MKL","full",[("scalar",()->scalar_mkl(sm,periods,depths)),
                                               ("grid",()->grid(gm,periods,depths))])
            ps,ds=periods[sampleidx],depths[sampleidx]
            sresults=record(pol,"CUDA","sample",[("scalar_cpu",()->scalar_cuda(sc,ps,ds)),
                ("grid_cpu",()->grid(gc,ps,ds;solver=:cpu)),
                ("grid_jacobi",()->grid(gc,ps,ds;solver=:jacobi))])
            compare(pol,"sample","grid_cpu",sresults[2],sresults[1],ps,ds)
            compare(pol,"sample","grid_jacobi",sresults[3],sresults[1],ps,ds)
            cres=record(pol,"CUDA","full",[("grid_cpu",()->grid(gc,periods,depths;solver=:cpu)),
                                            ("grid_jacobi",()->grid(gc,periods,depths;solver=:jacobi))])
            # Warmed on the subset above. Repeat the 10,000-call baseline
            # separately to keep the full scalar comparison practical.
            oldtimes = Float64[]
            oldfull = nothing
            for rep in 1:3
                GC.gc(false); CUDA.synchronize()
                t0 = time_ns()
                oldfull = scalar_cuda(sc,periods,depths)
                CUDA.synchronize()
                elapsed = (time_ns()-t0)/1000
                push!(oldtimes,elapsed)
                println(raw,"$pol,CUDA,full,scalar_cpu,$rep,$elapsed")
                println("$pol CUDA scalar full $rep: $elapsed us"); flush(stdout)
            end
            println(summary,"$pol,CUDA,full,scalar_cpu,$(median(oldtimes)),$(quantile(oldtimes,.1)),$(quantile(oldtimes,.9))")
            compare(pol,"full_cuda","grid_cpu",cres[1],oldfull,periods,depths)
            compare(pol,"full_cuda","grid_jacobi",cres[2],oldfull,periods,depths)
            compare(pol,"full","mkl_grid",mresults[2],mresults[1],periods,depths)
            compare(pol,"full","cuda_cpu",cres[1],mresults[1],periods,depths)
            compare(pol,"full","cuda_jacobi",cres[2],mresults[1],periods,depths)
        end
    finally
        close(raw);close(summary);close(accuracy)
    end
    println("Results: $out")
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    grid_bench()
end
