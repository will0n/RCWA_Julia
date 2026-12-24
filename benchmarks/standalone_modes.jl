# julia --project=. --threads=1 benchmarks/standalone_modes.jl BASE_ROOT
using LinearAlgebra, Statistics, Random, CUDA
length(ARGS)==1 || error("Pass the baseline checkout root")
module Baseline end
Base.include(Baseline,joinpath(abspath(ARGS[1]),"cpu","mkl.jl"))
include("../cpu/mkl.jl")
include("../cuda/cuda.jl")

function run()
    CUDA.functional() || error("CUDA required")
    CUDA.allowscalar(false)
    BLAS.set_num_threads(1)
    rng=MersenneTwister(31)
    out=mkpath(joinpath(@__DIR__,"results_standalone_modes"))
    open(joinpath(out,"summary.csv"),"w") do io
        println(io,"pol,N,angle,backend,nmodes,solver,median_us,p25_us,p75_us,q_error,eigen_error,residual,orthogonality,norm_error")
        for N in (15,40), theta in (asin(632.8/1200),deg2rad(20.)), pol in (:TE,:TM)
            a=(600.,.5,1.457,1.,1.,1.457,632.8,theta)
            fn=pol===:TE ? :modes_TE : :modes_TM
            old=getfield(Baseline.RCWA_MKL,fn)
            cpu=getfield(RCWA_MKL,fn)
            gpu=getfield(RCWA_CUDA,fn)
            kw=pol===:TM ? (;factorization=:li) : (;)
            ref=old(a...,-N,N;kw...)
            rounded=Float64.(Float32.(a))
            gpu_ref=old(rounded...,-N,N;kw...)
            jobs=Tuple{String,Int,String,Bool,Function}[
                ("old",2N+1,"cpu",false,()->old(a...,-N,N;kw...)),
                ("mkl",2N+1,"cpu",false,()->cpu(a...,-N,N;kw...)),
                ("mkl",7,"cpu",false,()->cpu(a...,-N,N;kw...,nmodes=7)),
                ("cuda",2N+1,"cpu",true,()->gpu(Float32.(a)...,-N,N;kw...)),
                ("cuda",2N+1,"jacobi",true,()->gpu(Float32.(a)...,-N,N;kw...,eigensolver=:jacobi)),
                ("cuda",7,"cpu",true,()->gpu(Float32.(a)...,-N,N;kw...,nmodes=7)),
                ("cuda",7,"jacobi",true,()->gpu(Float32.(a)...,-N,N;kw...,nmodes=7,eigensolver=:jacobi))]
            pol===:TE && push!(jobs,("mkl",7,"ipt",false,()->cpu(a...,-N,N;nmodes=7,eigensolver=:ipt)),
                ("cuda",7,"ipt",true,()->gpu(Float32.(a)...,-N,N;nmodes=7,eigensolver=:ipt)))
            sync(g)=g && CUDA.synchronize()
            for (_,_,_,g,fn) in jobs, _ in 1:3
                fn(); sync(g)
            end
            times=[Float64[] for _ in jobs]
            GC.gc(true)
            for _ in 1:21, j in randperm(rng,length(jobs))
                g,fn=jobs[j][4:5]
                sync(g)
                t=time_ns()
                fn(); sync(g)
                push!(times[j],(time_ns()-t)/1000)
            end
            n=2N+1
            toe(a,b)=[(i==j ? b : 0.)+(a-b)*sinc(.5*(i-j))*.5 for i in 1:n,j in 1:n]
            for (j,(backend,k,solver,g,fn)) in enumerate(jobs)
                p,_,nr,_,_,_,wave,angle = g ? rounded : a
                K=Diagonal(sin(angle) .- collect(-N:N)*(wave/p))
                E,P=toe(nr^2,1.),toe(inv(nr^2),1.)
                A=pol===:TE ? Matrix(K^2-E) : P\(K*(E\K)-I)
                metric=pol===:TE ? Matrix{Float64}(I,n,n) : P
                rawq,rawW=fn()
                q=ComplexF64.(Array(rawq))
                W=Float64.(Array(rawW))
                qref=(g ? gpu_ref : ref)[1][1:k]
                qerr=maximum(abs,q-qref)
                eigerr=maximum(abs,q.^2-qref.^2)
                residual=norm(A*W+W*Diagonal(q.^2))/max(norm(A*W),eps())
                gram=W'*metric*W-I
                orth=norm(gram-Diagonal(diag(gram)))
                normal=maximum(abs,diag(gram))
                @assert size(W)==(n,k) && all(isfinite,(qerr,residual,orth,normal))
                ts=times[j]
                println(io,join((pol,N,theta,backend,k,solver,median(ts),quantile(ts,.25),quantile(ts,.75),qerr,eigerr,residual,orth,normal),","))
            end
            flush(io)
        end
    end
end
run()
