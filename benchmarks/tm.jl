# julia --threads=16 benchmarks/tm.jl [--quick]
using CUDA, LinearAlgebra, Statistics, Random, TOML, SHA
include(joinpath(@__DIR__,"..","rcwa_CUDA.jl"))
include(joinpath(@__DIR__,"pointwise_tm.jl"))
include(joinpath(@__DIR__,"..","test","tm_reference.jl"))

function tm_bench()
    CUDA.functional() || error("A functional CUDA device is required")
    CUDA.allowscalar(false)
    quick = "--quick" in ARGS
    workers = min(16,Threads.nthreads())
    BLAS.set_num_threads(1)
    out = quick ? mktempdir(;cleanup=false) : joinpath(@__DIR__,"results_tm")
    mkpath(out)
    files=["rcwa_CUDA.jl","benchmarks/tm.jl","benchmarks/pointwise_tm.jl",
           "test/tm_reference.jl","experimental/small_eigen.jl","common/jacobi_kernel.jl","experimental/batched_jacobi.jl",
           "experimental/tm_scan.jl","common/tm_geometry.jl","experimental/te_scan.jl","te_propagation_kernels.jl"]
    open(joinpath(out,"environment.toml"),"w") do io
        TOML.print(io,Dict("julia"=>string(VERSION),"cuda"=>string(pkgversion(CUDA)),
            "gpu"=>CUDA.name(CUDA.device()),"blas"=>string(BLAS.get_config()),
            "threads"=>Threads.nthreads(),"workers"=>workers,"blas_threads"=>1,
            "baseline_commit"=>"e1dbd3c","warmups"=>quick ? 1 : 3,
            "samples"=>quick ? 3 : 9,"N"=>40,
            "parameters"=>"p=1,f=.37,d=.21,nr=1.65,ng=1.1,n1=1,n2=1.2; wavelength .68-.74 at theta=.11, angle .08-.14 at wavelength=.71, single (.71,.11)",
            "precision"=>"Old Float32; new shared material coefficients Float64; MKL symmetric eigensolve Float64, GPU Jacobi Float32; all propagation ComplexF32.",
            "timing"=>"Randomized interleaved synchronized wall time, including assembly, eigensolve and propagation. CPU and GPU outputs remain on GPU.",
            "accuracy"=>"Each discretization is compared with its own Float64 reference. Only strict methods are compared with the old implementation.",
            "sha256"=>Dict(f=>bytes2hex(sha256(read(joinpath(@__DIR__,"..",f)))) for f in files)))
    end
    raw,summary,accuracy = [open(joinpath(out,f),"w") for f in
                           ("samples.csv","summary.csv","accuracy.csv")]
    println(raw,"scan,Nc,batch,method,sample,us")
    println(summary,"scan,Nc,batch,method,median_us,p10_us,p90_us")
    println(accuracy,"scan,Nc,batch,method,point,DR_vs_reference,DT_vs_reference,energy_error,DR_vs_old_strict,DT_vs_old_strict,pass_reference")
    rng=MersenneTwister(6021)
    function record(kind,nc,n,jobs)
        println("Timing $kind Nc=$nc batch=$n")
        flush(stdout)
        for (_,fn) in jobs, _ in 1:(quick ? 1 : 3)
            fn(); CUDA.synchronize()
        end
        times=[Float64[] for _ in jobs]
        for sample in 1:(quick ? 3 : 9), j in randperm(rng,length(jobs))
            GC.gc(false); CUDA.synchronize()
            t=time_ns(); jobs[j][2](); CUDA.synchronize()
            push!(times[j],(time_ns()-t)/1000)
        end
        for (j,(name,_)) in enumerate(jobs)
            t=times[j]
            for (i,v) in enumerate(t)
                println(raw,"$kind,$nc,$n,$name,$i,$v")
            end
            println(summary,"$kind,$nc,$n,$name,$(median(t)),$(quantile(t,.1)),$(quantile(t,.9))")
        end
        flush(raw);flush(summary)
    end
    function host_matrix(x)
        a=Float64.(Array(x))
        ndims(a)==1 ? reshape(a,:,1) : a
    end
    try
        cases = quick ? [(:wavelength,8,5),(:angle,8,5)] :
            vcat([(:wavelength,128,nc) for nc in (1,5,9)], [(:angle,128,5)])
        # Single-point slanted incidence is timed separately from the scan API.
        push!(cases,(:single,1,1),(:single,1,5),(:single,1,9))
        for (kind,n,nc) in cases
            wl = kind==:wavelength ? collect(range(.68f0,.74f0;length=n)) : fill(.71f0,n)
            theta = kind==:angle ? collect(range(.08f0,.14f0;length=n)) : fill(.11f0,n)
            args(i)=(1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,wl[i],theta[i],Int32(40))
            old = if kind==:single
                ()->pointwise_fast_rcwa_TM(args(1)...,Int32(nc))
            else
                ()->begin
                    r,t=CUDA.zeros(Float32,2nc+1,n),CUDA.zeros(Float32,2nc+1,n)
                    for i in 1:n
                        ri,ti=pointwise_fast_rcwa_TM(args(i)...,Int32(nc))
                        copyto!(view(r,:,i),ri);copyto!(view(t,:,i),ti)
                    end
                    (r,t)
                end
            end
            jobs=Tuple{String,Function}[("pointwise_strict",old)]
            for factor in (:strict,:li,:direct_p), solver in (:cpu,:jacobi)
                fn = if kind==:single
                    ()->fast_rcwa_TM(args(1)...,Int32(nc);eigensolver=solver,
                                     factorization=factor,workers=workers)
                else
                    ()->fast_rcwa_TM(1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,wl,theta,
                                     Int32(40),Int32(nc);eigensolver=solver,
                                     factorization=factor,workers=workers)
                end
                push!(jobs,("$(factor)_$(solver)",fn))
            end
            record(kind,nc,n,jobs)
            oldr,oldt=host_matrix.(old())
            # Reuse each reference across solvers of the same discretization.
            refs=Dict(f=>[tm_reference(args(i);Nc=nc,factorization=f) for i in 1:n]
                      for f in (:strict,:li,:direct_p))
            for (name,fn) in jobs
                factor=startswith(name,"li_") ? :li : startswith(name,"direct_p_") ? :direct_p : :strict
                r,t=host_matrix.(fn())
                for i in 1:n
                    rr,tt=refs[factor][i]
                    er=maximum(abs.(r[:,i]-rr)); et=maximum(abs.(t[:,i]-tt))
                    en=abs(sum(r[:,i])+sum(t[:,i])-1)
                    dr=factor==:strict ? maximum(abs.(r[:,i]-oldr[:,i])) : ""
                    dt=factor==:strict ? maximum(abs.(t[:,i]-oldt[:,i])) : ""
                    ok = isapprox(r[:,i],rr;atol=2e-5,rtol=5e-4) && isapprox(t[:,i],tt;atol=2e-5,rtol=5e-4)
                    println(accuracy,"$kind,$nc,$n,$name,$i,$er,$et,$en,$dr,$dt,$ok")
                end
            end
            flush(accuracy)
        end
    finally
        close(raw);close(summary);close(accuracy)
    end
    convergence(joinpath(out,"convergence.csv");quick=quick)
    println("Results: $out")
end

function convergence(path;quick=false)
    # Compare only orders propagating in either exterior medium, indexed by
    # physical diffraction order. Compute the high-order reference once per case.
    open(path,"w") do io
        println(io,"case,factorization,N,Nc,DR_vs_high_li,DT_vs_high_li")
        for (label,nr) in (("dielectric",1.65),("high_contrast",3.5))
            makeargs(n)=(1.0,.37,.21,nr,1.1,1.0,1.2,.71,.11,n)
            high=quick ? 32 : 256
            rr,tt=tm_reference(makeargs(high);Nc=high,factorization=:li)
            orders=[m for m in -high:high if abs(sin(.11)-m*.71)<max(1.0,1.2)]
            for n in (quick ? (8,16) : (8,16,32,64,128)), f in (:strict,:li,:direct_p)
                r,t=tm_reference(makeargs(n);Nc=n,factorization=f)
                dr=maximum(abs(r[m+n+1]-rr[m+high+1]) for m in orders)
                dt=maximum(abs(t[m+n+1]-tt[m+high+1]) for m in orders)
                println(io,"$label,$f,$n,$n,$dr,$dt")
            end
        end
    end
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    tm_bench()
end
