# Run one entry point per process. A must run first (creates private reference arrays).
using LinearAlgebra, Statistics, Random, TOML
const route=ARGS[1]
const cache=abspath(ARGS[2])
const base=joinpath(cache,"base")
const out=mkpath(joinpath(@__DIR__,"results_apple_package"))
const tag=route*(length(ARGS)>2 ? ARGS[3] : "")
const repeat_run=length(ARGS)>2
const cold=time_ns()
if route in ("A","B")
    root=route=="A" ? base : dirname(@__DIR__)
    include(joinpath(root,"rcwa_appl.jl"))
    include(joinpath(root,"rcwa_metal.jl"))
    using Metal, AppleAccelerate
    const CPU=RCWA_Appl
    const GPU=RCWA_Metal
elseif route in ("C","D")
    using SimpleRCWA1D, AppleAccelerate, Metal
    const CPU=route=="C" ? backend(:apple) : RCWA_Appl
    const GPU=route=="C" ? backend(:metal) : RCWA_Metal
elseif route in ("E","F")
    if route=="F"
        using AppleAccelerate
    end
    using SimpleRCWA1D
    const CPU=SimpleRCWA1D
    const GPU=nothing
else
    error("choose A through F")
end
const load_s=(time_ns()-cold)/1e9
BLAS.set_num_threads(1)
const args=(600.,.5,500.,1.457,1.,1.,1.457,632.8,asin(632.8/1200))
const pool=Threads.nthreads(:default)
const initial=time_ns()
CPU.rcwa_TE(args...,15)
const first_cpu=(time_ns()-initial)/1e9
const first_gpu=if GPU!==nothing
    t=time_ns()
    GPU.rcwa_TE(Float32.(args)...,15)
    Metal.synchronize()
    (time_ns()-t)/1e9
else
    0.
end
open(joinpath(out,tag*".toml"),"w") do io
    sys(k)=readchomp(`sysctl -n $k`)
    TOML.print(io,Dict("route"=>route,"load_s"=>load_s,"first_TE15_cpu_s"=>first_cpu,
        "first_TE15_metal_s"=>first_gpu,"BLAS"=>string(BLAS.get_config()),
        "threads"=>pool,"blas_threads"=>BLAS.get_num_threads(),"Julia"=>string(VERSION),
        "chip"=>sys("machdep.cpu.brand_string"),"cores"=>sys("hw.ncpu"),"memory"=>sys("hw.memsize"),
        "macOS"=>readchomp(`sw_vers -productVersion`),
        "gpu"=>strip(only(filter(x->occursin("Total Number of Cores",x),readlines(`system_profiler SPDisplaysDataType`)))),
        "AppleAccelerate"=>route=="E" ? "" : string(pkgversion(AppleAccelerate)),
        "Metal"=>GPU===nothing ? "" : string(pkgversion(Metal))))
end
include("../test/apple_mode_reference.jl")

function job(api,kind,n,c,pol,factor,s;allorders=false)
    T=api===GPU ? Float32 : Float64
    p,f,d,r,g,n1,n2,w,t=T.(args)
    kw=pol==:TM ? (;factorization=factor) : (;)
    eig=api===GPU || kind==:modes || (GPU===nothing && pol==:TE) ? (;eigensolver=s) : (;)
    if kind==:modes
        fn=getfield(api,Symbol(:modes_,pol))
        return bindjob(fn,(p,f,r,g,n1,n2,w,t,-n,n),(;nmodes=c,kw...,eig...))
    elseif kind in (:grid,:large)
        fn=getfield(api,Symbol(:rcwa_,pol,:_grid))
        ps,ds=kind==:grid ? (604:1000,304:700) : (604:.1:1000,304:.1:700)
        return bindjob(fn,(ps,ds,.3,1.457,1.,1.,1.457,632.8,n),
            (;incidence=:littrow,Nc=c,orders=allorders ? (-c:c) : (-2:2),batch_size=:auto,workers=api===GPU ? 1 : :auto,eigensolver=s,kw...))
    elseif kind==:scan
        fn=getfield(api,Symbol(:fast_rcwa_,pol))
        waves=collect(range(T(610),T(680);length=128))
        return bindjob(fn,(p,f,d,r,g,n1,n2,waves,fill(t,128),n,c),(;kw...,eig...))
    end
    fn=getfield(api,Symbol(kind==:full ? :rcwa_ : :fast_rcwa_,pol))
    a=(p,f,d,r,g,n1,n2,w,t,n)
    bindjob(fn,kind==:full ? a : (a...,c),(;kw...,eig...))
end
bindjob(fn,a,kw)=()->fn(a...;kw...)
function measure(fn::F,gpu,reps,large) where F
    for i in 1:3
        large && GC.gc()
        fn()
        gpu && Metal.synchronize()
    end
    times=zeros(reps); bytes=zeros(Int,reps)
    for i in 1:reps
        large && GC.gc()
        gpu && Metal.synchronize()
        trial=@timed begin
            fn()
            gpu && Metal.synchronize()
        end
        times[i]=trial.time*1e6
        bytes[i]=trial.bytes
    end
    times,bytes,isconcretetype(Core.Compiler.return_type(fn,Tuple{}))
end
function compare(x,file,save)
    if save
        open(io->write(io,x),file,"w")
        return 0.
    end
    open(file) do io
        buf=Vector{eltype(x)}(undef,min(2^19,length(x)))
        delta=0.
        for i in 1:length(buf):length(x)
            a=view(buf,1:min(length(buf),length(x)-i+1))
            read!(io,a)
            @inbounds for j in eachindex(a)
                delta=max(delta,abs(x[i+j-1]-a[j]))
            end
        end
        @assert eof(io) && isfinite(delta)
        delta
    end
end
function energy(r,t)
    err=0.
    for j in axes(r,2),i in axes(r,1)
        e=0.
        @inbounds for k in axes(r,3)
            e+=Float64(r[i,j,k])+Float64(t[i,j,k])
        end
        err=max(err,abs(e-1))
    end
    err
end
function trial(raw,summary,id,api,kind,n,c,pol,factor,s)
    gpu=api===GPU
    key=join((gpu ? :metal : :cpu,kind,n,c,pol,factor,s),"_")
    fn=job(api,kind,n,c,pol,factor,s)
    reps=kind==:large ? 3 : kind==:grid ? (repeat_run ? 15 : 9) : (repeat_run ? 63 : 21)
    times,bytes,inferred=measure(fn,gpu,reps,kind==:large)
    for i in eachindex(times)
        println(raw,join((id,i,round(times[i];digits=3),bytes[i]),","))
    end
    v=fn()
    gpu && Metal.synchronize()
    device=gpu && first(v) isa MtlArray
    @assert device==(gpu && (kind!=:modes || s in (:ipt,:jacobi)))
    r,t=map(Array,v)
    @assert all(isfinite,r) && all(isfinite,t)
    data=if kind==:modes
        p,f,d,nr,ng,n1,n2,w,theta=(gpu ? Float32 : Float64).(args)
        ref=physical_reference((p,f,nr,ng,n1,n2,w,theta),-n,n,factor)
        err=mode_errors(ref,r,t)
        @assert size(r)==(c,) && size(t)==(2n+1,c)
        ("","","",values(err)...)
    else
        save=route=="A" && !repeat_run
        path=joinpath(cache,key)
        dr,dt=compare(r,path*"R",save),compare(t,path*"T",save)
        @assert max(dr,dt)<(gpu ? 2e-5 : 1e-9)
        e=kind in (:grid,:large) ? energy(map(Array,job(api,kind,n,c,pol,factor,s;allorders=true)())...) :
            maximum(abs,sum(Float64.(r)+Float64.(t);dims=1).-1)
        (dr,dt,e,ntuple(_->"",7)...)
    end
    row=(id,key,minimum(times),median(times),quantile(times,.25),quantile(times,.75),
         Int(median(bytes)),inferred,device,eltype(r),eltype(t),join(size(r),"x"),join(size(t),"x"),data...)
    println(summary,join(row,","))
    flush(raw);flush(summary)
end
function run(raw,summary)
    println(raw,"id,round,us,bytes")
    println(summary,"id,case,min_us,median_us,p25_us,p75_us,bytes,concrete,device,type1,type2,size1,size2,DR,DT,energy,qerr,muerr,residual,column,orth,normal,cluster")
    jobs=Tuple[]
    for api in (GPU===nothing ? (CPU,) : (CPU,GPU)), pol in (:TE,:TM)
        gpu=api===GPU
        for (kind,n,cs) in ((:full,15,(15,)),(:full,40,(40,)),(:fast,40,(3,5,9,15)),
                            (:modes,40,(7,81)),(:scan,40,(3,)),(:grid,40,(3,)),(:large,40,(3,)))
            gpu && kind==:large && continue
            GPU===nothing && kind==:scan && continue
            for c in cs
                solvers=Symbol[:cpu]
                gpu && push!(solvers,:jacobi)
                kind==:modes && push!(solvers,:auto)
                if pol==:TE && ((gpu && (kind==:modes ? c<=19 : c<=9)) || (!gpu && kind==:modes && c<81))
                    push!(solvers,:ipt)
                end
                for s in solvers, factor in (pol==:TE ? (:te,) : kind==:large ? (:li,) : (:li,:strict,:direct_p))
                    push!(jobs,(api,kind,n,c,pol,factor,s))
                end
            end
        end
    end
    if repeat_run
        # Repeat the union of flagged cases across A/B/C/D, without changing
        # baseline or selecting measurements by their repeat result.
        function medians(v)
            rows=readlines(joinpath(out,v*"_summary.csv"))[2:end]
            Dict(x[2]=>parse(Float64,x[4]) for x in split.(rows,','))
        end
        a,b,c,d=map(medians,("A","B","C","D"))
        flagged=Set(k for k in keys(a) if max(b[k],c[k],d[k])>1.05a[k] || d[k]>1.05c[k])
        filter!(jobs) do j
            api,kind,n,nc,pol,factor,s=j
            join((api===GPU ? :metal : :cpu,kind,n,nc,pol,factor,s),"_") in flagged
        end
    end
    shuffle!(MersenneTwister(1010),jobs)
    sort!(jobs;by=j->j[2]==:large)
    for (id,j) in enumerate(jobs)
        println(id," ",j[2:end]);flush(stdout)
        trial(raw,summary,id,j...)
    end
end
open(joinpath(out,tag*"_raw.csv"),"w") do raw
    open(joinpath(out,tag*"_summary.csv"),"w") do summary
        run(raw,summary)
    end
end
