# julia --project=apple --threads=auto benchmarks/apple_truncation.jl
using Metal, LinearAlgebra, Statistics, Random, Test
include("../rcwa_appl.jl")
include("../rcwa_metal.jl")
Metal.functional() || error("Metal required")
Metal.allowscalar(false)
BLAS.set_num_threads(1)
const OUT = joinpath(@__DIR__,"results_apple_grid")
const PS,DS = collect(604:4:1000),collect(304:4:700)
const WORKERS = min(16,Threads.nthreads())

function problem(pol,solver,nc)
    gpu = solver != :accelerate
    T = gpu ? Float32 : Float64
    api = gpu ? RCWA_Metal : RCWA_Appl
    grid = getfield(api,Symbol("rcwa_",pol,"_grid"))
    scalar = getfield(api,Symbol("fast_rcwa_",pol))
    ps,ds = T.(PS),T.(DS)
    f,nr,ng,n1,n2,w = T.((.3,1.457,1,1,1.457,632.8))
    opts = gpu ? (;eigensolver=solver) : (;)
    pol == :TM && (opts = (;opts...,factorization=:li))
    run = () -> grid(ps,ds,f,nr,ng,n1,n2,w,15;Nc=nc,orders=-2:2,
                     incidence=:littrow,batch_size=1024,workers=WORKERS,opts...)
    function point(i,j)
        theta = asin(w/(2n1*ps[i]))
        r,t = scalar(ps[i],f,ds[j],nr,ng,n1,n2,w,theta,15,nc;opts...)
        rows = nc-1:nc+3
        Array(r)[rows],Array(t)[rows]
    end
    run,point
end

function host(result)
    @assert all(x->size(x)==(100,100,5),result)
    a = map(x->Float64.(Array(x)),result)
    @assert all(x->all(isfinite,x),a)
    a
end

function verify(raw,summary)
    rng = MersenneTwister(915)
    println(raw,"pol,solver,Nc,sample,us")
    println(summary,"pol,solver,Nc,median_us,p10_us,p90_us,DR_scalar,DT_scalar,DR_full,DT_full,DR_cpu_same,DT_cpu_same,energy_error,ipt_accepted,ipt_jacobi")
    @test_throws ArgumentError problem(:TE,:ipt,15)[1]()
    for pol in (:TE,:TM)
        solvers = pol == :TE ? (:accelerate,:cpu,:jacobi,:ipt) : (:accelerate,:cpu,:jacobi)
        full = Dict(s=>host(problem(pol,s,15)[1]()) for s in solvers if s != :ipt)
        jobs = [(s,nc) for nc in (5,9) for s in solvers]
        runs = Dict(k=>problem(pol,k...) for k in jobs)
        times = Dict(k=>Float64[] for k in jobs)
        for k in jobs, _ in 1:2
            runs[k][1](); Metal.synchronize()
        end
        for sample in 1:5, k in shuffle(rng,jobs)
            fn = runs[k][1]
            GC.gc(false); Metal.synchronize()
            start = time_ns()
            fn()
            k[1] == :accelerate || Metal.synchronize()
            us = (time_ns()-start)/1000
            push!(times[k],us)
            println(raw,"$pol,$(k[1]),$(k[2]),$sample,$us")
        end
        flush(raw)
        for k in jobs
            solver,nc = k
            run,point = runs[k]
            result = host(run())
            ref = full[solver == :ipt ? :jacobi : solver]
            cpu = host(runs[(:accelerate,nc)][1]())
            diff(a) = map((x,y)->maximum(abs,x-y),result,a)
            dr,dt = diff(ref)
            cr,ct = diff(cpu)
            energy = maximum(abs,sum(result[1]+result[2];dims=3) .- 1)
            sr,st = 0.,0.
            for i in eachindex(PS), j in eachindex(DS)
                r,t = point(i,j)
                sr = max(sr,maximum(abs,r-result[1][i,j,:]))
                st = max(st,maximum(abs,t-result[2][i,j,:]))
            end
            @test max(sr,st) <= (solver == :accelerate ? 1e-7 : 3e-5)
            flags = ("","")
            if solver == :ipt
                ratios = 632.8f0 ./ Float32.(PS)
                A = RCWA_Metal.te_scan_matrices(1f0,.3f0,1.457f0,1f0,1f0,ratios,asin.(ratios ./ 2),15)
                _,_,codes = RCWA_Metal._metal_eigen(A,2nc+1,16-nc:16+nc;ipt=true,return_status=true)
                flags = (count(==(0),codes),count(==(1),codes))
                @test sum(flags) == length(PS)
            end
            s = times[k]
            line = join((pol,solver,nc,median(s),quantile(s,.1),quantile(s,.9),
                         sr,st,dr,dt,cr,ct,energy,flags...),",")
            println(summary,line); flush(summary)
            println(line); flush(stdout)
        end
    end
end

mkpath(OUT)
@testset "Apple truncated grids and IPT" begin
    open(joinpath(OUT,"truncation_samples.csv"),"w") do raw
        open(joinpath(OUT,"truncation.csv"),"w") do summary
            verify(raw,summary)
        end
    end
end
