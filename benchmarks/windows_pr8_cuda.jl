# Usage: julia --threads=16 --project=. benchmarks/windows_pr8_cuda.jl BASE PREVIOUS
using CUDA, LinearAlgebra, Statistics, Random
module Base8 end
module Win8 end
for (m,d) in zip((Base8,Win8),ARGS)
    Base.include(m,joinpath(abspath(d),"cuda","cuda.jl"))
end
include("../cuda/cuda.jl")
include("../cpu/mkl.jl")
function main()
    CUDA.allowscalar(false)
    BLAS.set_num_threads(1)
    rng=MersenneTwister(803)
    out=mkpath(joinpath(@__DIR__,"results_windows_pr8"))
    confirm="confirm" in ARGS
    rounds=confirm ? 61 : 15
    prefix=joinpath(out,(confirm ? "confirm_" : "cuda_")*string(pkgversion(CUDA)))
    args=(604:1000,304:700,.3,1.457,1.,1.,1.457,632.8,40)
    open(prefix*".csv","w") do io
      open(prefix*"_raw.csv","w") do raw
        println(io,"pol,solver,version,median_ms,p25_ms,p75_ms,allocated,DR_main,DT_main,DR_prev,DT_prev,DR_ref,DT_ref,energy")
        println(raw,"pol,solver,version,round,ms,allocated")
        for pol in (confirm ? (:TE,) : (:TE,:TM))
            kw=pol==:TM ? (;factorization=:li) : (;)
            name=pol==:TM ? :rcwa_TM_grid : :rcwa_TE_grid
            ref=getfield(RCWA_MKL,name)(args...;Nc=3,orders=-2:2,workers=16,kw...)
            for s in (pol==:TE ? (:cpu,:jacobi,:ipt,:auto) : (:cpu,:jacobi,:auto))
                confirm && !(s in (:ipt,:auto)) && continue
                fs=map(m->getfield(m,name),(Base8.RCWA_CUDA,Win8.RCWA_CUDA,RCWA_CUDA))
                solve(i,o=-2:2)=fs[i](args...;incidence=:littrow,Nc=3,orders=o,eigensolver=s,kw...)
                versions=("41a45e1","6dd565f","90d9fed")
                for i in 1:3, _ in 1:3
                    solve(i); CUDA.synchronize()
                end
                GC.gc(true)
                ts=zeros(3,rounds); alloc=similar(ts)
                for j in 1:rounds, i in randperm(rng,3)
                    CUDA.synchronize()
                    m=@timed begin
                        solve(i)
                        CUDA.synchronize()
                    end
                    ts[i,j]=m.time*1e3
                    alloc[i,j]=m.bytes
                    println(raw,join((pol,s,versions[i],j,ts[i,j],m.bytes),","))
                end
                results=[map(Array,solve(i)) for i in 1:3]
                delta(x,y)=map((a,b)->maximum(abs,a-b),x,y)
                @assert maximum(delta(results[1],results[3]))<2e-5
                @assert results[2]==results[3]
                for i in 1:3
                    r,t=map(Array,solve(i,-3:3))
                    energy=maximum(abs,sum(Float64.(r).+Float64.(t);dims=3).-1)
                    @assert isfinite(energy)
                    x=results[i]
                    v=ts[i,:]
                    println(io,join((pol,s,versions[i],median(v),quantile(v,.25),quantile(v,.75),
                        median(alloc[i,:]),delta(x,results[1])...,delta(x,results[2])...,delta(x,ref)...,energy),","))
                end
                flush(io);flush(raw)
            end
        end
      end
    end
end
main()
