# julia --project=windows --threads=1 benchmarks/external_rcwa.jl
using LinearAlgebra, Statistics, Random, CUDA
import RigorousCoupledWaveAnalysis as R
include("../cpu/mkl.jl")
include("../cuda/cuda.jl")

function external(a,tm,gpu,method)
    p,f,d,nr,ng,n1,n2,w,theta,N = a
    top,bot = R.ConstantPerm(n1^2),R.ConstantPerm(n2^2)
    layer = R.PatternedLayer(d,[R.ConstantPerm(ng^2),R.ConstantPerm(nr^2)],[R.Rectangle(f,1.)])
    model = R.RCWAModel([layer],top,bot)
    g = R.rcwagrid(N,0,p,p,rad2deg(theta),0.,w,top,gpu)
    source = if iszero(theta)
        # The normalized cross product in rcwasource is undefined at normal
        # incidence. Use the azimuth-zero limit (Ex,Ey) = (-1,0) or (0,1).
        v = zeros(ComplexF64,2*(2N+1))
        v[N+1+(tm ? 0 : 2N+1)] = tm ? -1 : 1
        gpu ? CuArray(v) : v
    else
        R.rcwasource(g)[tm ? 2 : 1]
    end
    method(source,model,g,w)
end

function local_rt(a,tm,gpu,factor,solver)
    m = gpu ? RCWA_CUDA : RCWA_MKL
    args = gpu ? (Float32.(a[1:9])...,a[10]) : a
    opts = gpu ? (;eigensolver=solver) : (;)
    r,t = tm ? m.rcwa_TM(args...;opts...,factorization=factor) : m.rcwa_TE(args...;opts...)
    sum(r),sum(t)
end

function main()
    BLAS.set_num_threads(1)
    CUDA.allowscalar(false)
    @show pkgversion(R) pkgversion(CUDA) CUDA.name(CUDA.device())
    rng = MersenneTwister(412)
    out = mkpath(joinpath(@__DIR__,"results_external_rcwa"))
    open(joinpath(out,"summary.csv"),"w") do io
        println(io,"p,f,N,pol,method,median_ms,p25_ms,p75_ms,R,T,energy_error,delta_etm")
        for (p,f) in ((600.,.5),(800.,.3)), N in (15,40), tm in (false,true)
            a = (p,f,500.,1.457,1.,1.,1.457,632.8,asin(632.8/(2p)),N)
            pol = tm ? "TM" : "TE"
            jobs = Tuple{String,Function}[]
            for gpu in (false,true)
                tag = gpu ? "gpu" : "cpu"
                for (name,fn) in (gpu ? () : (("etm",R.etm_reftra),("srcwa",R.srcwa_reftra)))
                    push!(jobs,(name*"_"*tag,()->external(a,tm,gpu,fn)))
                end
                for factor in (tm ? (:strict,:li) : (:te,)), solver in (gpu ? (:cpu,:jacobi) : (:cpu,))
                    push!(jobs,("local_$(tag)_$(factor)_$(solver)",()->local_rt(a,tm,gpu,factor,solver)))
                end
            end
            ref = jobs[1][2]()
            times = [Float64[] for j in jobs]
            for (_,fn) in jobs, _ in 1:2
                fn()
                CUDA.synchronize()
            end
            GC.gc(true)
            for _ in 1:11, j in randperm(rng,length(jobs))
                name,fn = jobs[j]
                CUDA.synchronize()
                start = time_ns()
                fn()
                occursin("_gpu",name) && CUDA.synchronize()
                push!(times[j],(time_ns()-start)/1e6)
            end
            for (j,(name,fn)) in enumerate(jobs)
                r,t = fn()
                @assert isfinite(r+t)
                delta = max(abs(r-ref[1]),abs(t-ref[2]))
                v = times[j]
                println(io,join((p,f,N,pol,name,median(v),quantile(v,.25),quantile(v,.75),r,t,abs(r+t-1),delta),","))
            end
            flush(io)
            println((p,N,pol))
        end
    end
end
abspath(PROGRAM_FILE) == (@__FILE__) && main()
