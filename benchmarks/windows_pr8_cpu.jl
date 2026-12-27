# Two historical archive roots, then current working tree. Keep large references on disk.
using LinearAlgebra, Statistics, Random
module Base8 end
module Win8 end
for (m,d) in zip((Base8,Win8), "isolated" in ARGS ? ARGS[1:1] : ARGS)
    Base.include(m,joinpath(abspath(d),"cpu","mkl.jl"))
end
const isolated = "isolated" in ARGS
if !isolated
    include("../cpu/mkl.jl")
end
const out=mkpath(joinpath(@__DIR__,"results_windows_pr8"))
function solve(fn,n,w)
    p,d=604:.1:1000,304:.1:700
    kw=w==0 ? (;) : (;workers=w)
    fn(p[1:n],d[1:n],.3,1.457,1.,1.,1.457,632.8,40;Nc=3,orders=-2:2,incidence=:littrow,kw...)
end
function trial(io,cache,pol,fn,i,w,rep)
    GC.gc(true)
    m=@timed solve(fn,3961,w)
    errs=map(("R","T"),m.value) do tag,x
        path=joinpath(cache,tag)
        @assert size(x)==(3961,3961,5)
        if i==1 && (w==0 || (isolated && rep==1))
            open(f->write(f,x),path,"w")
            return 0.
        end
        open(path) do f
            b=Vector{Float64}(undef,2^20)
            delta=0.
            for j in 1:length(b):length(x)
                v=view(b,1:min(length(x)-j+1,length(b)))
                read!(f,v)
                @inbounds for k in eachindex(v)
                    delta=max(delta,abs(v[k]-x[j+k-1]))
                end
            end
            @assert eof(f)
            delta
        end
    end
    @assert maximum(errs)<1e-10
    println(io,join((pol,("41a45e1","6dd565f","90d9fed")[i],w,BLAS.get_num_threads(),rep,m.time,m.bytes,m.gctime,errs...),","))
    flush(io)
end
function main()
    orig=BLAS.get_num_threads()
    pool=Threads.nthreads()
    rng=MersenneTwister(812)
    open(joinpath(out,isolated ? "isolated.csv" : "cpu.csv"),"w") do io
        println(io,"pol,version,workers_zero_default,blas,repeat,seconds,bytes,gc,DR,DT")
        for pol in (:TE,:TM)
            mktempdir() do cache
                fns=map(m->getfield(m,pol==:TE ? :rcwa_TE_grid : :rcwa_TM_grid),isolated ? (Base8.RCWA_MKL,) : (Base8.RCWA_MKL,Win8.RCWA_MKL,RCWA_MKL))
                BLAS.set_num_threads(orig)
                for fn in fns,w in (0,pool)
                    solve(fn,64,w)
                end
                if isolated
                    BLAS.set_num_threads(1)
                    for rep in 1:3
                        trial(io,cache,pol,fns[1],1,pool,rep)
                    end
                    return
                end
                trial(io,cache,pol,fns[1],1,0,1)
                for rep in 1:3,i in shuffle(rng,[2,3])
                    trial(io,cache,pol,fns[i],i,0,rep)
                end
                BLAS.set_num_threads(1)
                for rep in 1:3,i in shuffle(rng,[2,3])
                    trial(io,cache,pol,fns[i],i,pool,rep)
                end
            end
        end
    end
end
main()
