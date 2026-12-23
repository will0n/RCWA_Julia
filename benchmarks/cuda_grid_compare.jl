# julia --project=. --threads=16 benchmarks/cuda_grid_compare.jl BASE_ROOT
using CUDA, LinearAlgebra, Statistics, Random, Test, TOML, SHA
module Baseline end
Base.include(Baseline,joinpath(abspath(ARGS[1]),"rcwa_CUDA.jl"))
include("../cpu/mkl.jl")
include("../cuda/cuda.jl")
const OLD = Baseline.RCWA_CUDA
const NEW = RCWA_CUDA
const OUT = joinpath(@__DIR__,"results_cuda_grid","tuned")
const WORKERS = min(16,Threads.nthreads())
BLAS.set_num_threads(1)
CUDA.allowscalar(false)

function grid(api,pol,nc,solver)
    T = api === RCWA_MKL ? Float64 : Float32
    fn = pol == :TE ? api.rcwa_TE_grid : api.rcwa_TM_grid
    args = (T.(604:4:1000),T.(304:4:700),T(.3),T(1.457),one(T),one(T),T(1.457),T(632.8),15)
    kw = pol == :TM ? (;factorization=:li) : (;)
    () -> fn(args...;Nc=nc,orders=-2:2,incidence=:littrow,batch_size=1024,
             workers=WORKERS,eigensolver=solver,kw...)
end

function propagation(pol,nc)
    ps,ds = Float32.(604:4:1000),Float32.(304:4:700)
    wave = 632.8f0
    angles = asin.(wave ./ (2 .* ps))
    modes = if pol == :TE
        A = NEW.te_scan_matrices(1f0,.3f0,1.457f0,1f0,1f0,wave ./ ps,angles,15)
        (NEW.te_scan_modes(A,nc;backend=:jacobi)...,nothing)
    else
        NEW.tm_scan_modes(ps,.3f0,1.457f0,1f0,1f0,fill(wave,100),angles,15,nc;backend=:jacobi,factorization=:li)
    end
    args = (ps,ds,1f0,1.457f0,wave,angles,15,nc,modes...,collect(-2:2),1024)
    return ()->OLD._grid_propagate(args...), ()->NEW._grid_propagate(args...)
end

function measure(raw,summary)
    rng = MersenneTwister(514)
    println(raw,"pol,Nc,method,sample,ms")
    println(summary,"pol,Nc,method,median_ms,p10_ms,p90_ms,DR_old,DT_old,DR_f64,DT_f64,energy")
    for pol in (:TE,:TM), nc in (15,9,5)
        ref = grid(RCWA_MKL,pol,nc,:cpu)()
        methods = Tuple{String,Function}[]
        for solver in (pol == :TE && nc < 15 ? (:cpu,:jacobi,:ipt) : (:cpu,:jacobi))
            push!(methods,("old_$solver",grid(OLD,pol,nc,solver)),("new_$solver",grid(NEW,pol,nc,solver)))
        end
        oldprop,newprop = propagation(pol,nc)
        push!(methods,("old_propagation",oldprop),("new_propagation",newprop))
        times = [Float64[] for _ in methods]
        for (_,fn) in methods, _ in 1:3
            fn(); CUDA.synchronize()
        end
        for sample in 1:9, j in randperm(rng,length(methods))
            name,fn = methods[j]
            GC.gc(false); CUDA.synchronize()
            start = time_ns()
            fn(); CUDA.synchronize()
            ms = (time_ns()-start)/1e6
            push!(times[j],ms)
            println(raw,"$pol,$nc,$name,$sample,$ms")
        end
        fields = [map(x->Float64.(Array(x)),fn()) for (_,fn) in methods]
        for (j,(name,_)) in enumerate(methods)
            r,t = fields[j]
            @test size(r)==size(t)==(100,100,5)
            @test all(isfinite,r) && all(isfinite,t)
            old = fields[isodd(j) ? j : j-1]
            diff(a) = (maximum(abs,r-a[1]),maximum(abs,t-a[2]))
            energy = maximum(abs,sum(r+t;dims=3) .- 1)
            s = times[j]
            line = join((pol,nc,name,median(s),quantile(s,.1),quantile(s,.9),
                         diff(old)...,diff(ref)...,energy),",")
            println(summary,line); println(line)
            @test maximum(diff(old)) < 2e-5
            @test maximum(diff(ref)) < 1e-4
        end
        foreach(flush,(raw,summary,stdout))
    end
end

mkpath(OUT)
open(joinpath(OUT,"environment.toml"),"w") do io
    TOML.print(io,Dict("julia"=>string(VERSION),"cuda"=>string(pkgversion(CUDA)),
        "gpu"=>CUDA.name(CUDA.device()),"workers"=>WORKERS,"blas_threads"=>1,
        "baseline"=>"4db8796","batch_size"=>1024,"warmups"=>3,"samples"=>9,
        "parameters"=>"100x100 p=604:4:1000 d=304:4:700 f=.3 nr=n2=1.457 ng=n1=1 lambda=632.8 N=15 Littrow -2:2 TM Li",
        "sha256"=>Dict(f=>bytes2hex(sha256(read(joinpath(@__DIR__,"..",f)))) for f in
           ("cuda/grid_boundary.jl","cuda/propagation.jl","cuda/cuda.jl","benchmarks/cuda_grid_compare.jl"))))
end
@testset "CUDA grid versus baseline" begin
    open(joinpath(OUT,"samples.csv"),"w") do raw
        open(joinpath(OUT,"summary.csv"),"w") do summary
            measure(raw,summary)
        end
    end
end
