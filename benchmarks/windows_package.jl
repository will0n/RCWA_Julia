# Pass the archived main source tree as the first argument.
using MKL, CUDA, SimpleRCWA1D, Statistics, Random, LinearAlgebra, TOML
module Before
include(joinpath(abspath(ARGS[1]),"cpu","mkl.jl"))
include(joinpath(abspath(ARGS[1]),"cuda","cuda.jl"))
end
BLAS.set_num_threads(1)
CUDA.allowscalar(false)
const args=(600.,.5,500.,1.457,1.,1.,1.457,632.8,asin(632.8/1200))
const out=mkpath(joinpath(@__DIR__,"results_windows_package"))
const nameset=("main","namespace","backend")
include("../test/apple_mode_reference.jl")
function job(api,gpu,kind,n,c,pol,factor,s;allorders=false)
    T=gpu ? Float32 : Float64
    p,f,d,r,g,n1,n2,w,t=T.(args)
    kw=pol==:TM ? (;factorization=factor) : (;)
    eig=gpu || kind==:modes ? (;eigensolver=s) : (;)
    if kind==:modes
        fn=getfield(api,Symbol(:modes_,pol))
        return bindjob(fn,(p,f,r,g,n1,n2,w,t,-n,n),(;nmodes=c,kw...,eig...))
    elseif kind in (:grid,:large)
        fn=getfield(api,Symbol(:rcwa_,pol,:_grid))
        ps,ds=kind==:grid ? (604:1000,304:700) : (604:.1:1000,304:.1:700)
        return bindjob(fn,(ps,ds,.3,1.457,1.,1.,1.457,632.8,n),
            (;incidence=:littrow,Nc=c,orders=allorders ? (-c:c) : (-2:2),batch_size=:auto,workers=gpu ? 1 : :auto,eigensolver=s,kw...))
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

function measure(f::F,gpu) where F
    gpu && CUDA.synchronize()
    t=@timed begin
        f()
        gpu && CUDA.synchronize()
    end
    t.time*1e6,t.bytes
end
function checkfn(f::F,gpu) where F
    x=f()
    @assert all(v->(v isa CuArray)==gpu,x)
    @assert all(v->all(isfinite,v),x)
    map(Array,x)
end
gpualloc(f::F) where F = CUDA.@allocated f()

function run(io,raw)
    rng=MersenneTwister(1010)
    probe="probe" in ARGS
    probe && (rng=MersenneTwister(8080))
    repeat_run="repeat" in ARGS
    flagged=Set{String}()
    if repeat_run
        rows=split.(readlines(joinpath(out,"standard.csv"))[2:end],',')
        for i in 1:3:length(rows)
            a,d,b=(parse(Float64,rows[j][5]) for j in i:i+2)
            (d>1.05min(a,b) || abs(d/a-1)>0.05 || occursin("_grid_",rows[i][1])) &&
                push!(flagged,rows[i][1])
        end
    end
    println(io,"case,route,n,min_us,median_us,p25,p75,host_bytes,device_bytes,delta1,delta2,qerr,muerr,residual,column,orth,normal,cluster")
    println(raw,"case,route,round,us,host_bytes")
    for gpu in (false,true), (kind,n,cs) in ((:full,15,[15]),(:full,40,[40]),(:fast,40,[3,5,9,15]),(:modes,40,[7,81]),(:scan,40,[3]),(:grid,40,[3]),(:large,40,[3])), pol in (:TE,:TM), c in cs
        large=kind==:large
        probe && (gpu || kind!=:grid) && continue
        large && gpu && continue
        !gpu && kind==:scan && continue
        large == ("large" in ARGS) || continue
        apis=gpu ? [Before.RCWA_CUDA,RCWA_CUDA,backend(:cuda)] : [Before.RCWA_MKL,RCWA_MKL,backend(:mkl)]
        large && pop!(apis)
        solvers=gpu ? [:cpu,:jacobi,:auto] : [:cpu]
        pol==:TE && (gpu && (kind==:modes ? c==7 : c<=9) || (!gpu && kind==:modes && c==7)) && push!(solvers,:ipt)
        for s in solvers, factor in (pol==:TE ? (:te,) : kind==:modes ? (:li,:strict,:direct_p) : (:li,))
            key=join((gpu ? :cuda : :mkl,kind,n,c,pol,factor,s),"_")
            repeat_run && !(key in flagged) && continue
            println(key);flush(stdout)
            fns=[job(m,gpu,kind,n,c,pol,factor,s) for m in apis]
            reps=large ? 3 : kind==:grid ? 11 : 41
            repeat_run && (reps=kind==:grid ? 21 : 101)
            probe && (reps=61)
            ts=zeros(length(apis),reps); alloc=similar(ts)
            for j in -2:reps, i in randperm(rng,length(apis))
                (large || probe) && GC.gc()
                t,b=measure(fns[i],gpu)
                j<=0 && continue
                ts[i,j]=t;alloc[i,j]=b
                println(raw,join((key,nameset[i],j,t,b),","))
            end
            baseline=checkfn(fns[1],gpu)
            for i in eachindex(fns)
                r,t=i==1 ? baseline : checkfn(fns[i],gpu)
                diff=map((a,b)->maximum(abs,a.-b),baseline,(r,t))
                err=ntuple(_->"",7)
                if kind==:modes
                    p,f,d,nr,ng,n1,n2,w,theta=(gpu ? Float32 : Float64).(args)
                    ref=physical_reference((p,f,nr,ng,n1,n2,w,theta),-n,n,factor)
                    err=values(mode_errors(ref,r,t))
                    diff=(diff[1],"")
                else
                    @assert maximum(diff)<(gpu ? 2e-5 : 1e-9)
                end
                v=ts[i,:]
                bytes=gpu ? gpualloc(fns[i]) : 0
                println(io,join((key,nameset[i],reps,minimum(v),median(v),quantile(v,.25),
                    quantile(v,.75),median(alloc[i,:]),bytes,diff...,err...),","))
            end
            flush(io);flush(raw)
        end
    end
end
prefix="probe" in ARGS ? "probe" : "large" in ARGS ? "large" : "repeat" in ARGS ? "repeat" : "standard"
open(joinpath(out,prefix*".toml"),"w") do io
    TOML.print(io,Dict("Julia"=>string(VERSION),"threads"=>Threads.nthreads(),"BLAS"=>BLAS.get_num_threads(),
        "CUDA"=>string(pkgversion(CUDA)),"gpu"=>CUDA.name(CUDA.device()),"MKL"=>string(pkgversion(MKL))))
end
open(joinpath(out,prefix*".csv"),"w") do io
    open(joinpath(out,prefix*"_raw.csv"),"w") do raw
        run(io,raw)
    end
end
