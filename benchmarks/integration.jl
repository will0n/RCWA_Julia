# julia --threads=16 benchmarks/integration.jl PATH_TO_BASE_6390e0a
using CUDA, LinearAlgebra, Statistics, Random, TOML, SHA

length(ARGS) in (1,2) || error("Pass the extracted 6390e0a directory and optionally --confirm")
const CONFIRM = "--confirm" in ARGS
const BASE_ROOT=abspath(ARGS[1])
const ROOT=dirname(@__DIR__)
module OldMKL end
module NewMKL end
module OldCUDA end
module NewCUDA end
for (mod,root,file) in ((OldMKL,BASE_ROOT,"rcwa_MKL.jl"),
                        (NewMKL,ROOT,"rcwa_MKL.jl"),
                        (OldCUDA,BASE_ROOT,"rcwa_CUDA.jl"),
                        (NewCUDA,ROOT,"rcwa_CUDA.jl"))
    Base.include(mod,joinpath(root,file))
end
include(joinpath(ROOT,"test","reference_rcwa.jl"))
include(joinpath(ROOT,"test","tm_reference.jl"))

function integration_bench()
    CUDA.functional() || error("A functional CUDA device is required")
    Threads.nthreads() >= 16 || error("Launch with --threads=16")
    CUDA.allowscalar(false)
    BLAS.set_num_threads(1)
    out=joinpath(@__DIR__,CONFIRM ? "results_integration_confirm" : "results_integration")
    count = CONFIRM ? 31 : 11
    mkpath(out)
    open(joinpath(out,"environment.toml"),"w") do io
        TOML.print(io,Dict("julia"=>string(VERSION),"cuda"=>string(pkgversion(CUDA)),
            "gpu"=>CUDA.name(CUDA.device()),"blas"=>string(BLAS.get_config()),
            "threads"=>Threads.nthreads(),"blas_threads"=>1,"workers"=>16,
            "baseline_commit"=>"6390e0a","warmups"=>3,"samples"=>count,
            "single_repeats"=>CONFIRM ? 5 : 1,
            "baseline_sha256"=>Dict(f=>bytes2hex(sha256(read(joinpath(BASE_ROOT,f)))) for f in ("rcwa_MKL.jl","rcwa_CUDA.jl")),
            "current_sha256"=>Dict(f=>bytes2hex(sha256(read(joinpath(ROOT,f)))) for f in ("rcwa_MKL.jl","rcwa_CUDA.jl","experimental/te_scan.jl","experimental/tm_scan.jl","common/cpu_solver.jl","common/cpu_modes.jl","common/tm_geometry.jl","common/jacobi_kernel.jl","experimental/ipt_kernel.jl","experimental/small_eigen.jl")),
            "timing"=>"Randomized interleaved complete calls, wall microseconds, CUDA synchronized. MKL scans loop over scalar Float64 calls. CUDA scans use paired Float32 vectors. Outputs remain in their native memory.",
            "accuracy"=>"Each backend is compared with its same-precision old implementation and independent Float64 reference using its actual input values. TM defaults to Li."))
    end
    raw,summary,accuracy=[open(joinpath(out,f),"w") for f in
                          ("samples.csv","summary.csv","accuracy.csv")]
    println(raw,"pol,case,N,Nc,points,method,sample,us")
    println(summary,"pol,case,N,Nc,points,method,median_us,p10_us,p90_us")
    println(accuracy,"pol,case,N,Nc,points,method,point,DR_vs_old,DT_vs_old,DR_vs_ref,DT_vs_ref,energy_error")
    rng=MersenneTwister(6390)
    function record(pol,label,nc,n,jobs)
        println("Timing $pol $label Nc=$nc"); flush(stdout)
        gpu = startswith(pol,"CUDA")
        for (_,fn) in jobs, _ in 1:3
            fn();gpu && CUDA.synchronize()
        end
        samples=[Float64[] for _ in jobs]
        repeats = CONFIRM && n == 1 ? 5 : 1
        for sample in 1:count, j in randperm(rng,length(jobs))
            GC.gc(false);gpu && CUDA.synchronize()
            t=time_ns()
            for _ in 1:repeats
                jobs[j][2]()
                gpu && CUDA.synchronize()
            end
            push!(samples[j],(time_ns()-t)/(1000*repeats))
        end
        for (j,(name,_)) in enumerate(jobs)
            s=samples[j]
            for (i,t) in enumerate(s)
                println(raw,"$pol,$label,40,$nc,$n,$name,$i,$t")
            end
            println(summary,"$pol,$label,40,$nc,$n,$name,$(median(s)),$(quantile(s,.1)),$(quantile(s,.9))")
        end
        flush(raw);flush(summary)
    end
    matrix(x)=begin
        y=Float64.(Array(x))
        ndims(y)==1 ? reshape(y,:,1) : y
    end
    function compare(pol,label,nc,n,name,result,old,refs)
        r,t=matrix.(result);ro,to=matrix.(old)
        for i in 1:n
            rr,tt=refs[i]
            dr=maximum(abs.(r[:,i]-ro[:,i]));dt=maximum(abs.(t[:,i]-to[:,i]))
            er=maximum(abs.(r[:,i]-rr));et=maximum(abs.(t[:,i]-tt))
            en=abs(sum(r[:,i])+sum(t[:,i])-1)
            println(accuracy,"$pol,$label,40,$nc,$n,$name,$i,$dr,$dt,$er,$et,$en")
        end
        flush(accuracy)
    end
    try
        for tm in (false,true), (label,n,nc) in (("single",1,1),("single",1,5),
                                                   ("single",1,9),("wavelength",128,5))
            pol=tm ? "TM" : "TE"
            wl=n==1 ? [.71] : collect(range(.68,.74;length=n))
            theta=fill(.11,n)
            args(i)=(1.0,.37,.21,1.65,1.1,1.0,1.2,wl[i],theta[i],40)

            mklfn=tm ? :fast_rcwa_TM : :fast_rcwa_TE
            oldm=getfield(OldMKL,mklfn);newm=getfield(NewMKL,mklfn)
            oldc=getfield(OldCUDA,mklfn);newc=getfield(NewCUDA,mklfn)
            # MKL always evaluates the same scalar API at each wavelength.
            pack(xs)=(hcat((x[1] for x in xs)...),hcat((x[2] for x in xs)...))
            function mcall(fn,f)
                kw = isnothing(f) ? (;) : (;factorization=f)
                n==1 && return fn(args(1)...,nc;kw...)
                pack([fn(args(i)...,nc;kw...) for i in 1:n])
            end
            mjobs=Tuple{String,Function}[]
            factors=tm ? (nothing,:strict,:direct_p) : (nothing,)
            for f in factors
                key = isnothing(f) ? "default" : string(f)
                push!(mjobs,("old_$key",()->mcall(oldm,f)),("new_$key",()->mcall(newm,f)))
            end
            record("MKL_"*pol,label,nc,n,mjobs)
            for (j,f) in enumerate(factors)
                ref=[tm ? tm_reference(args(i);Nc=nc,factorization=something(f,:li)) :
                         reference_rcwa(false,args(i);Nc=nc) for i in 1:n]
                compare("MKL_"*pol,label,nc,n,mjobs[2j][1],mjobs[2j][2](),mjobs[2j-1][2](),ref)
            end
            wl32,th32=Float32.(wl),Float32.(theta)
            prefix=(1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0)
            function cuda_call(fn;solver=nothing)
                kw = isnothing(solver) ? (;) : (;eigensolver=solver)
                if n==1
                    return fn(prefix...,wl32[1],th32[1],40,nc;kw...)
                end
                return fn(prefix...,wl32,th32,40,nc;kw...,workers=16)
            end
            cjobs=Tuple{String,Function}[]
            for solver in (tm ? (:cpu,:jacobi) : (:cpu,:jacobi,:ipt))
                push!(cjobs,("old_$solver",()->cuda_call(oldc;solver)),
                            ("new_$solver",()->cuda_call(newc;solver)))
            end
            record("CUDA_"*pol,label,nc,n,cjobs)
            # References receive the exact Float32 input values.
            args32(i)=(prefix...,wl32[i],th32[i],40)
            crefs=[tm ? tm_reference(args32(i);Nc=nc,factorization=:li) :
                        reference_rcwa(false,args32(i);Nc=nc) for i in 1:n]
            for j in 2:2:length(cjobs)
                compare("CUDA_"*pol,label,nc,n,cjobs[j][1],cjobs[j][2](),cjobs[j-1][2](),crefs)
            end
        end
    finally
        close(raw);close(summary);close(accuracy)
    end
    println("Results: $out")
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    integration_bench()
end
