# julia --project=. --threads=1 benchmarks/single_point.jl BASE_ROOT
using CUDA, LinearAlgebra, Statistics, Random, TOML, SHA
length(ARGS)==1 || error("Pass the extracted 43ef286 directory")
const BASE=abspath(ARGS[1])
const ROOT=dirname(@__DIR__)
module OldCPU end
module OldGPU end
Base.include(OldCPU,joinpath(BASE,"cpu","mkl.jl"))
Base.include(OldGPU,joinpath(BASE,"cuda","cuda.jl"))
include("../cpu/mkl.jl")
include("../cuda/cuda.jl")
include("../test/reference_rcwa.jl")
include("../test/tm_reference.jl")

function ipt_status(a,N,nc)
    p,f,_,nr,ng,n1,_,wave,theta = a
    E = RCWA_MKL._tm_convolution(nr^2,ng^2,f,2N+1)
    A = Diagonal([(n1*sin(theta)-i*(wave/p))^2 for i=-N:N])-E
    return RCWA_MKL._ipt_te_modes(A,2nc+1)[3] ? "accepted" : "MKL"
end

function single_point_bench()
    CUDA.functional() || error("CUDA device required")
    CUDA.allowscalar(false)
    BLAS.set_num_threads(1)
    out=joinpath(@__DIR__,"results_single_point")
    mkpath(out)
    open(joinpath(out,"environment.toml"),"w") do io
        TOML.print(io,Dict("julia"=>string(VERSION),"cuda"=>string(pkgversion(CUDA)),
            "cpu"=>Sys.cpu_info()[1].model,"gpu"=>CUDA.name(CUDA.device()),"blas"=>string(BLAS.get_config()),
            "blas_threads"=>1,"baseline"=>"43ef286","samples"=>15,"repeats"=>3,
            "warmups"=>4,"timing"=>"Complete scalar calls; wall time including CUDA synchronization.",
            "sha256"=>Dict(replace(relpath(path,ROOT),'\\'=>'/')=>
                bytes2hex(sha256(replace(read(path,String),"\r\n"=>"\n")))
                for dir in ("cpu","cuda","common","benchmarks")
                for path in (dir=="benchmarks" ? [joinpath(ROOT,dir,"single_point.jl")] :
                             filter(p->endswith(p,".jl"),[joinpath(r,f) for (r,_,fs) in walkdir(joinpath(ROOT,dir)) for f in fs]))
            )))
    end
    raw,summary,acc=[open(joinpath(out,f),"w") for f in ("samples.csv","summary.csv","accuracy.csv")]
    println(raw,"case,backend,pol,N,Nc,method,sample,us")
    println(summary,"case,backend,pol,N,Nc,method,median_us,p10_us,p90_us")
    println(acc,"case,backend,pol,N,Nc,method,DR_old,DT_old,DR_ref,DT_ref,energy,cpu_ipt")
    rng=MersenneTwister(441)
    try
        for scenario in (:oblique,:littrow), gpu in (false,true), pol in (:TE,:TM), N in (15,40), k in unique((1,5,9,N))
            gpu || pol === :TE || continue
            scenario === :littrow && !(k==5 || N==k==15) && continue
            name=gpu ? "CUDA" : "MKL"
            old=gpu ? OldGPU.RCWA_CUDA : OldCPU.RCWA_MKL
            new=gpu ? RCWA_CUDA : RCWA_MKL
            full = k == N
            sym=full ? (pol===:TE ? :rcwa_TE : :rcwa_TM) :
                       (pol===:TE ? :fast_rcwa_TE : :fast_rcwa_TM)
            of,nf=getfield(old,sym),getfield(new,sym)
            T=gpu ? Float32 : Float64
            a=scenario===:oblique ? T.((1,.37,.21,1.65,1.1,1,1.2,.71,.11)) :
                (T(800),T(.3),T(500),T(1.457),T(1),T(1),T(1.457),T(632.8),asin(T(632.8)/T(1600)))
            args=full ? (a...,N) : (a...,N,k)
            kw=pol===:TM ? (;factorization=:li) : (;)
            jobs=Tuple{String,Function}[("old",()->of(args...;kw...)),
                                        ("default",()->nf(args...;kw...))]
            if gpu
                push!(jobs,("cpu_cublas",()->nf(args...;kw...,eigensolver=:cpu,boundary=:cublas)))
                k<=15 && push!(jobs,("cpu_tiled",()->nf(args...;kw...,eigensolver=:cpu,boundary=:tiled)))
                solver=pol===:TE && k<=9 ? :ipt : :jacobi
                push!(jobs,("gpu_cublas",()->nf(args...;kw...,eigensolver=solver,boundary=:cublas)))
                push!(jobs,("gpu_old",()->of(args...;kw...,eigensolver=solver)))
                k<=15 && push!(jobs,("gpu_tiled",()->nf(args...;kw...,eigensolver=solver,boundary=:tiled)))
            else
                push!(jobs,("ipt",()->nf(args...;eigensolver=:ipt)))
            end
            sync() = gpu && CUDA.synchronize()
            for (_,fn) in jobs, _ in 1:4
                fn(); sync()
            end
            GC.gc(true)
            times=[Float64[] for _ in jobs]
            for sample in 1:15, j in randperm(rng,length(jobs))
                sync()
                t=time_ns()
                for _ in 1:3
                    jobs[j][2](); sync()
                end
                us=(time_ns()-t)/3000
                push!(times[j],us)
                println(raw,"$scenario,$name,$pol,$N,$k,$(jobs[j][1]),$sample,$us")
            end
            reference=pol===:TE ? reference_rcwa(false,(a...,N);Nc=k) :
                                  tm_reference((a...,N);Nc=k,factorization=:li)
            default_old=map(Array,jobs[1][2]())
            gpu_old=gpu ? map(Array,jobs[findfirst(x->first(x)=="gpu_old",jobs)][2]()) : nothing
            for (j,(label,fn)) in enumerate(jobs)
                result = fn()
                r,t=Float64.(Array(result[1])),Float64.(Array(result[2]))
                baseline = startswith(label,"gpu_") ? gpu_old : default_old
                status = label=="ipt" ? ipt_status(a,N,k) : "-"
                vals=(maximum(abs,r-baseline[1]),maximum(abs,t-baseline[2]),
                      maximum(abs,r-reference[1]),maximum(abs,t-reference[2]),abs(sum(r)+sum(t)-1))
                all(isfinite,vals) || error("nonfinite $name $pol $N $k $label")
                println(acc,"$scenario,$name,$pol,$N,$k,$label,",join(vals,","),",",status)
                d=times[j]
                println(summary,"$scenario,$name,$pol,$N,$k,$label,$(median(d)),$(quantile(d,.1)),$(quantile(d,.9))")
            end
            flush(raw); flush(summary); flush(acc)
        end
    finally
        close(raw); close(summary); close(acc)
    end
end
abspath(PROGRAM_FILE)==(@__FILE__) && single_point_bench()
