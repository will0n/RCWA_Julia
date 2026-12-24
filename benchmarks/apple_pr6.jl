# julia --project=apple --threads=auto benchmarks/apple_pr6.jl BASE {grid|point|verify|stages|confirm|eigen}
using Metal, AppleAccelerate, LinearAlgebra, Statistics, Random, TOML, Test
module Old end
module New end
for (scope,root) in ((Old,abspath(ARGS[1])),(New,dirname(@__DIR__))), f in ("rcwa_appl.jl","rcwa_metal.jl")
    Base.include(scope,joinpath(root,f))
end
Metal.functional() || error("Metal required")
BLAS.set_num_threads(1)
const W = Threads.nthreads()
const OUT = joinpath(@__DIR__,"results_apple_pr6")
mkpath(OUT)
const rng = MersenneTwister(613)
const PS,DS = collect(604:4:1000),collect(304:4:700)
const configs = [(n,c) for n in (10,15,25,40) for c in (n==15 ? (15,2,3,5,7,9) : (2,3,5,7,9))]
const mode = ARGS[2]
const files = IO[]
function csv(name,header)
    io = open(joinpath(OUT,name*".csv"),"w")
    push!(files,io)
    println(io,header)
    io
end
row(io,args...) = println(io,join(args,","))
const keys6 = "case,pol,N,Nc,factor,method,version"
const raw = mode in ("verify","eigen") ? nothing : csv(mode*"_samples",keys6*",round,us,bytes")
const stats = mode in ("verify","eigen") ? nothing : csv(mode*"_summary",keys6*",min_us,median_us,p25_us,p75_us,median_bytes,speedup")
const jobs = Tuple{String,String,Bool,Function}[]
function record(key,reps)
    println(key);flush(stdout)
    for (_,_,gpu,fn) in jobs, _ in 1:3
        fn(); gpu && Metal.synchronize()
    end
    ts = [Float64[] for j in jobs]
    mem = [Int[] for j in jobs]
    for i in 1:reps,j in randperm(rng,length(jobs))
        name,v,gpu,fn = jobs[j]
        gpu && Metal.synchronize()
        m = @timed begin
            fn()
            gpu && Metal.synchronize()
        end
        push!(ts[j],m.time*1e6);push!(mem[j],m.bytes)
        row(raw,key,name,v,i,last(ts[j]),m.bytes)
    end
    for (j,(name,v,_,_)) in enumerate(jobs)
        s=ts[j]
        row(stats,key,name,v,minimum(s),median(s),quantile(s,.25),quantile(s,.75),
            median(mem[j]),median(ts[isodd(j) ? j : j-1])/median(s))
    end
    foreach(flush,files)
end
function api(mod,m)
    m in (:a1,:amt,:a64,:a32) ? mod.RCWA_Appl : mod.RCWA_Metal
end
gpu(m) = api(New,m) === New.RCWA_Metal
typ(m) = gpu(m) || m==:a32 ? Float32 : Float64
solvers(p,c) = p==:TE && c<=9 ? (:cpu,:jacobi,:ipt) : (:cpu,:jacobi)
factor(p) = p==:TE ? :te : :li
kw(f) = f==:te ? (;) : (;factorization=f)
function grid(mod,m,p,n,c;allrows=false,batch=1024)
    T=typ(m)
    fn=getfield(api(mod,m),Symbol("rcwa_",p,"_grid"))
    args=(T.(PS),T.(DS),T(.3),T(1.457),one(T),one(T),T(1.457),T(632.8),n)
    opts=(;incidence=:littrow,Nc=c,orders=allrows ? (-c:c) : (-2:2),batch_size=batch,
          workers=m==:a1 ? 1 : W,eigensolver=gpu(m) ? m : :cpu,kw(factor(p))...)
    ()->fn(args...;opts...)
end
function addpair(builder,m)
    for (v,mod) in (("old",Old),("new",New))
        push!(jobs,(String(m),v,gpu(m),builder(mod)))
    end
end
function gridtiming()
    for (n,c) in configs,p in (:TE,:TM)
        empty!(jobs)
        for m in (:a1,:amt,solvers(p,c)...)
            addpair(mod->grid(mod,m,p,n,c),m)
        end
        record("grid,$p,$n,$c,$(factor(p))",9)
    end
end
try
    if mode=="grid"
        open(joinpath(OUT,"environment.toml"),"w") do io
            TOML.print(io,Dict("Julia"=>string(VERSION),"threads"=>W,"BLAS"=>string(BLAS.get_config()),
              "blas_threads"=>BLAS.get_num_threads(),"Metal"=>string(pkgversion(Metal)),
              "AppleAccelerate"=>string(pkgversion(AppleAccelerate)),"chip"=>readchomp(`sysctl -n machdep.cpu.brand_string`),
              "cpu_cores"=>readchomp(`sysctl -n hw.ncpu`),"memory_bytes"=>readchomp(`sysctl -n hw.memsize`),
              "gpu"=>strip(only(filter(x->occursin("Total Number of Cores",x),readlines(`system_profiler SPDisplaysDataType`)))),
              "os"=>readchomp(`sw_vers -productVersion`),"baseline"=>"43ef286","pr"=>"e19bf9e","seed"=>613))
        end
        gridtiming()
    else
        include("apple_pr6_"*mode*".jl")
    end
finally
    foreach(close,files)
end
