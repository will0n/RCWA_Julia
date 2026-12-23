# julia --threads=16 benchmarks/layout.jl PATH_TO_BASE_995dd4f
using CUDA, LinearAlgebra, Statistics, Random, TOML, SHA

const CONFIRM = length(ARGS)==2 && ARGS[2]=="--confirm"
length(ARGS)==1 || CONFIRM || error("Pass the extracted 995dd4f directory and optional --confirm")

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
const CPU_API = NewMKL.RCWA_MKL
const CUDA_API = NewCUDA.RCWA_CUDA
include(joinpath(ROOT,"test","reference_rcwa.jl"))
include(joinpath(ROOT,"test","tm_reference.jl"))

function layout_sources()
    files = ["rcwa_CUDA.jl","rcwa_MKL.jl"]
    for dir in ("cpu","cuda","common")
        isdir(joinpath(ROOT,dir)) || continue
        for (root,_,names) in walkdir(joinpath(ROOT,dir)), name in names
            endswith(name,".jl") && push!(files,relpath(joinpath(root,name),ROOT))
        end
    end
    files
end

function layout_bench()
    CUDA.functional() || error("A functional CUDA device is required")

    CUDA.allowscalar(false)
    BLAS.set_num_threads(1)
    out=joinpath(@__DIR__,CONFIRM ? "results_layout_confirm" : "results_layout")
    count = 21
    mkpath(out)
    open(joinpath(out,"environment.toml"),"w") do io
        TOML.print(io,Dict("julia"=>string(VERSION),"cuda"=>string(pkgversion(CUDA)),
            "gpu"=>CUDA.name(CUDA.device()),"blas"=>string(BLAS.get_config()),
            "threads"=>Threads.nthreads(),"blas_threads"=>1,"workers"=>min(16,Threads.nthreads()),
            "baseline_commit"=>"995dd4f","warmups"=>3,"samples"=>count,
            "single_repeats"=>CONFIRM ? 15 : 5,
            "baseline_sha256"=>Dict(f=>bytes2hex(sha256(read(joinpath(BASE_ROOT,f)))) for f in ("rcwa_MKL.jl","rcwa_CUDA.jl")),
            "current_sha256"=>Dict(f=>bytes2hex(sha256(read(joinpath(ROOT,f)))) for f in layout_sources()),
            "timing"=>"Randomized interleaved complete calls, wall microseconds, CUDA synchronized. MKL scans loop over scalar Float64 calls. CUDA scans use paired Float32 vectors. Outputs remain in their native memory.",
            "accuracy"=>"Each backend is compared with its same-precision old implementation and independent Float64 reference using its actual input values. TM defaults to Li."))
    end
    raw,summary,accuracy=[open(joinpath(out,f),"w") for f in
                          ("samples.csv","summary.csv","accuracy.csv")]
    println(raw,"pol,case,Nc,points,method,sample,us")
    println(summary,"pol,case,Nc,points,method,median_us,p10_us,p90_us")
    println(accuracy,"pol,case,Nc,points,method,point,DR_vs_old,DT_vs_old,DR_vs_ref,DT_vs_ref,energy_error")
    rng=MersenneTwister(CONFIRM ? 2703 : 6390)
    function record(pol,label,nc,n,jobs)
        println("Timing $pol $label Nc=$nc"); flush(stdout)
        gpu = startswith(pol,"CUDA")
        for (_,fn) in jobs, _ in 1:3
            fn();gpu && CUDA.synchronize()
        end
        samples=[Float64[] for _ in jobs]
        repeats = n == 1 ? (CONFIRM ? 15 : 5) : 1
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
                println(raw,"$pol,$label,$nc,$n,$name,$i,$t")
            end
            println(summary,"$pol,$label,$nc,$n,$name,$(median(s)),$(quantile(s,.1)),$(quantile(s,.9))")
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
            println(accuracy,"$pol,$label,$nc,$n,$name,$i,$dr,$dt,$er,$et,$en")
        end
        flush(accuracy)
    end
    try
        for tm in (false,true), (label,n,nc) in (("single",1,1),("single",1,5),
                                                   ("single",1,9),("full_order",1,15),("wavelength",128,5))
            pol=tm ? "TM" : "TE"
            wl=n==1 ? [.71] : collect(range(.68,.74;length=n))
            theta=fill(.11,n)
            N = label=="full_order" ? 15 : 40
            args(i)=(1.0,.37,.21,1.65,1.1,1.0,1.2,wl[i],theta[i],N)

            mklfn=label=="full_order" ? (tm ? :rcwa_TM : :rcwa_TE) : (tm ? :fast_rcwa_TM : :fast_rcwa_TE)
            oldm=getfield(OldMKL,mklfn);newm=getfield(CPU_API,mklfn)
            oldc=getfield(OldCUDA,mklfn);newc=getfield(CUDA_API,mklfn)
            # MKL always evaluates the same scalar API at each wavelength.
            pack(xs)=(hcat((x[1] for x in xs)...),hcat((x[2] for x in xs)...))
            function mcall(fn,f)
                kw = isnothing(f) ? (;) : (;factorization=f)
                label=="full_order" && return fn(args(1)...;kw...)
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
                    label=="full_order" && return fn(prefix...,wl32[1],th32[1],N;kw...)
                    return fn(prefix...,wl32[1],th32[1],N,nc;kw...)
                end
                return fn(prefix...,wl32,th32,N,nc;kw...,workers=min(16,Threads.nthreads()))
            end
            cjobs=Tuple{String,Function}[]
            for solver in (label=="full_order" ? (:cpu,:jacobi) : tm ? (:cpu,:jacobi) : (:cpu,:jacobi,:ipt))
                push!(cjobs,("old_$solver",()->cuda_call(oldc;solver)),
                            ("new_$solver",()->cuda_call(newc;solver)))
            end
            record("CUDA_"*pol,label,nc,n,cjobs)
            # References receive the exact Float32 input values.
            args32(i)=(prefix...,wl32[i],th32[i],N)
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
    layout_bench()
end
