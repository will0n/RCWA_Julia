# julia --project=apple --threads=auto benchmarks/metal_grid_compare.jl BASE_ROOT
using Metal, LinearAlgebra, Statistics, Random, Test
module Baseline end
Base.include(Baseline,joinpath(abspath(ARGS[1]),"rcwa_metal.jl"))
include("../rcwa_appl.jl")
include("../rcwa_metal.jl")
BLAS.set_num_threads(1)
Metal.functional() || error("Metal device required")
const OUT = joinpath(@__DIR__,"results_metal_grid")
mkpath(OUT)

function job(api,pol,nc,solver)
    T = api === RCWA_Appl ? Float64 : Float32
    fn = getfield(api,Symbol("rcwa_",pol,"_grid"))
    args = (T.(604:4:1000),T.(304:4:700),T(.3),T(1.457),one(T),one(T),T(1.457),T(632.8),15)
    kw = pol == :TM ? (;factorization=:li) : (;)
    () -> fn(args...;Nc=nc,orders=-2:2,incidence=:littrow,batch_size=1024,
             workers=min(16,Threads.nthreads()),eigensolver=solver,kw...)
end

function measure(raw,summary)
    rng = MersenneTwister(514)
    println(raw,"pol,Nc,method,sample,ms")
    println(summary,"pol,Nc,method,median_ms,p10_ms,p90_ms,DR_old,DT_old,DR_f64,DT_f64,energy")
    for pol in (:TE,:TM), nc in (15,9,5)
        methods = Tuple{String,Function}[("accelerate",job(RCWA_Appl,pol,nc,:cpu))]
        for solver in (pol == :TE && nc < 15 ? (:cpu,:jacobi,:ipt) : (:cpu,:jacobi))
            push!(methods,("old_$solver",job(Baseline.RCWA_Metal,pol,nc,solver)),
                          ("new_$solver",job(RCWA_Metal,pol,nc,solver)))
        end
        times = [Float64[] for _ in methods]
        for (_,fn) in methods, _ in 1:3
            fn(); Metal.synchronize()
        end
        for sample in 1:9, j in randperm(rng,length(methods))
            name,fn = methods[j]
            GC.gc(false); Metal.synchronize()
            start = time_ns()
            fn()
            j == 1 || Metal.synchronize()
            ms = (time_ns()-start)/1e6
            push!(times[j],ms)
            println(raw,"$pol,$nc,$name,$sample,$ms")
        end
        fields = [map(x->Float64.(Array(x)),fn()) for (_,fn) in methods]
        for (j,(name,_)) in enumerate(methods)
            r,t = fields[j]
            @test size(r)==size(t)==(100,100,5)
            @test all(isfinite,r) && all(isfinite,t)
            old = fields[j>1 && isodd(j) ? j-1 : j]
            if j>1 && isodd(j)
                @test (r,t) == old
            end
            diff(a) = (maximum(abs,r-a[1]),maximum(abs,t-a[2]))
            energy = maximum(abs,sum(r+t;dims=3) .- 1)
            s = times[j]
            line = join((pol,nc,name,median(s),quantile(s,.1),quantile(s,.9),
                         diff(old)...,diff(fields[1])...,energy),",")
            println(summary,line); println(line)
        end
        foreach(flush,(raw,summary,stdout))
    end
end

@testset "Metal grid versus baseline" begin
    open(joinpath(OUT,"samples.csv"),"w") do raw
        open(joinpath(OUT,"summary.csv"),"w") do summary
            measure(raw,summary)
        end
    end
end
