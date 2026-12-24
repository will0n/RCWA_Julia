using LinearAlgebra, Metal, AppleAccelerate, Statistics, Random, TOML
include("../test/apple_mode_reference.jl")
module Old end
module New end
for (m,dir) in ((Old,abspath(ARGS[1])),(New,dirname(@__DIR__))), file in ("rcwa_appl.jl","rcwa_metal.jl")
    Base.include(m,joinpath(dir,file))
end
BLAS.set_num_threads(1)
const OUT=mkpath(joinpath(@__DIR__,"results_apple_standalone_modes"))
const RNG=MersenneTwister(707)
open(joinpath(OUT,"environment.toml"),"w") do io
TOML.print(io,Dict(
    "baseline"=>"df0c279","parent"=>"693f647","seed"=>707,
    "Julia"=>string(VERSION),"Metal"=>string(pkgversion(Metal)),
    "threads"=>Threads.nthreads(),"blas_threads"=>BLAS.get_num_threads(),
    "BLAS"=>string(BLAS.get_config()),"os"=>readchomp(`sw_vers -productVersion`),
    "AppleAccelerate"=>string(pkgversion(AppleAccelerate)),"chip"=>readchomp(`sysctl -n machdep.cpu.brand_string`),
    "cpu_cores"=>readchomp(`sysctl -n hw.ncpu`),"memory_bytes"=>readchomp(`sysctl -n hw.memsize`),
    "gpu"=>strip(only(filter(x->occursin("Total Number of Cores",x),readlines(`system_profiler SPDisplaysDataType`))))))
end
function build(backend,a,n,k,kind,s)
    m=s==:old ? Old : New
    api=backend==:metal ? m.RCWA_Metal : m.RCWA_Appl
    fn=kind==:te ? api.modes_TE : api.modes_TM
    opts=kind==:te ? (;) : (;factorization=kind)
    s==:old && return ()->fn(a...,-n,n;opts...)
    ()->fn(a...,-n,n;nmodes=k,eigensolver=s,opts...)
end
function reason(b,a,n,k,s)
    s==:ipt || return :na
    if b==:metal
        return last(New.RCWA_Metal.modes_TE(a...,-n,n;nmodes=k,eigensolver=s,return_stats=true)).reasons[1]
    end
    last(New.RCWA_Appl._paired_ipt(a,-n,n,k)) ? :accepted : :direct
end
function measure(raw,out,id,n,angle,kind)
    a=(600.,.5,1.457,1.,1.,1.457,632.8,angle==:lit ? asin(632.8/1200) : deg2rad(20.))
    refs=Dict(T=>physical_reference(T.(a),-n,n,kind) for T in (Float32,Float64))
    jobs=Tuple{Symbol,Symbol,Int,Function}[]
    m=2n+1
    for b in (:a64,:a32,:metal), k in (m,1,3,5,7,11,15,19), s in (:old,:cpu,:jacobi,:auto,:ipt)
        s==:old && k!=m && continue
        s in (:jacobi,:auto) && b!=:metal && continue
        s==:ipt && (kind!=:te || k>19) && continue
        push!(jobs,(b,s,k,build(b,b==:a64 ? a : Float32.(a),n,k,kind,s)))
    end
    times=zeros(21,length(jobs))
    bytes=similar(times)
    for i in -2:21, j in randperm(RNG,length(jobs))
        b,s,k,fn=jobs[j]
        gpu=b==:metal && s in (:jacobi,:ipt)
        gpu && Metal.synchronize()
        t=@timed begin
            fn()
            gpu && Metal.synchronize()
        end
        i<=0 && continue
        times[i,j]=t.time*1e6
        bytes[i,j]=t.bytes
        println(raw,join((id+j,i,round(times[i,j];digits=3),t.bytes),","))
    end
    old=Dict()
    for (j,(b,s,k,fn)) in enumerate(jobs)
        q,W=fn()
        @assert size(q)==(k,) && size(W)==(m,k)
        T=b==:a64 ? Float64 : Float32
        ref=refs[T]
        err=mode_errors(ref,q,W)
        t=times[:,j]
        med=median(t)
        if s==:old
            old[b]=(med,Array(q))
        end
        speed=k==m ? old[b][1]/med : ""
        dq=maximum(abs,ComplexF64.(Array(q))-old[b][2][1:k])
        rounding=maximum(abs,ref.q[1:k]-refs[Float64].q[1:k])
        status=reason(b,T.(a),n,k,s)
        row=(id+j,n,angle,kind,b,s,k,minimum(t),med,quantile(t,.25),quantile(t,.75),
             Int(median(bytes[:,j])),speed,dq,rounding,values(err)...,status,length(q),
             size(W)...,eltype(q),eltype(W),W isa MtlArray ? :device : :host)
        println(out,join(row,","))
    end
    flush(raw);flush(out)
    println((n,angle,kind));flush(stdout)
    id+length(jobs)
end
open(joinpath(OUT,"raw.csv"),"w") do raw
    open(joinpath(OUT,"summary.csv"),"w") do out
        println(raw,"id,round,us,bytes")
        println(out,"id,N,angle,kind,backend,solver,k,min_us,median_us,p25,p75,bytes,speedup,old_q,input_q,qerr,muerr,residual,column,orth,normal,cluster,status,qsize,rows,cols,qtype,Wtype,location")
        id=0
        for n in (40,15,10,25), angle in (:lit,:oblique),kind in (:te,:li,:strict,:direct_p)
            id=measure(raw,out,id,n,angle,kind)
        end
    end
end
