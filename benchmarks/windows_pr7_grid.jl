# Run with julia --project=. --threads=16 benchmarks/windows_pr7_grid.jl BASE_ROOT
using CUDA, LinearAlgebra, Statistics, Random
length(ARGS)==1 || error("Pass baseline root (693f647)")
module Old end
Base.include(Old,joinpath(abspath(ARGS[1]),"cpu","mkl.jl"))
Base.include(Old,joinpath(abspath(ARGS[1]),"cuda","cuda.jl"))
include("../cpu/mkl.jl")
include("../cuda/cuda.jl")

function sweep()
    CUDA.functional() || error("CUDA required")
    CUDA.allowscalar(false)
    BLAS.set_num_threads(1)
    repeat_slow=get(ENV,"PR7_REPEAT","0")=="1"
    rng=MersenneTwister(repeat_slow ? 729 : 728)
    out=mkpath(joinpath(@__DIR__,"results_windows_pr7"))
    slow=Set{String}()
    if repeat_slow
        for line in readlines(joinpath(out,"grid_pairs.csv"))[2:end]
            fields=split(line,',')
            parse(Float64,fields[8]) < 0.90 && push!(slow,join(fields[1:5],","))
        end
        out=mkpath(joinpath(out,"repeat"))
    end
    open(joinpath(out,"grid.csv"),"w") do summary
      open(joinpath(out,"grid_raw.csv"),"w") do raw
        println(summary,"case,pol,N,Nc,solver,version,min_ms,median_ms,p25_ms,p75_ms,bytes,delta_DR,delta_DT,energy_error")
        println(raw,"case,pol,N,Nc,solver,version,round,ms,bytes")
        periods,depths=604:4:1000,304:4:700
        for pol in (:TE,:TM), N in (15,40), nc in (1,5,9,15,40), kind in (:grid,:single,:paired)
            nc<=N || continue
            kind===:grid && !((N==15 && nc in (5,9,15)) || (N==40 && nc in (1,5,9))) && continue
            kind!==:grid && !((N==40 && nc in (1,5,9)) || (N==15 && nc==15)) && continue
            for solver in (:mkl,:cpu,:jacobi,:ipt,:auto)
                solver===:ipt && (pol===:TM || nc>9) && continue
                repeat_slow && !("$kind,$pol,$N,$nc,$solver" in slow) && continue
                versions = (Old,Main)
                function run(v; allorders=false)
                    c = v===Old ? Old.RCWA_MKL : RCWA_MKL
                    g = v===Old ? Old.RCWA_CUDA : RCWA_CUDA
                    k=nc
                    orders=allorders ? (-k:k) : (-min(2,k):min(2,k))
                    if kind===:grid
                        mod = solver===:mkl ? c : g
                        fn = pol===:TE ? mod.rcwa_TE_grid : mod.rcwa_TM_grid
                        kw = pol===:TM ? (;factorization=:li) : (;)
                        opts = solver===:mkl ? (;workers=16) : (;eigensolver=solver,batch_size=1024)
                        r,t=fn(periods,depths,.3,1.457,1.,1.,1.457,632.8,N;
                               Nc=k,orders,incidence=:littrow,kw...,opts...)
                    else
                        mod = solver===:mkl ? c : g
                        fn = pol===:TE ? mod.fast_rcwa_TE : mod.fast_rcwa_TM
                        kw = pol===:TM ? (;factorization=:li) : (;)
                        opts = solver===:mkl ? (;) : (;eigensolver=solver)
                        p=600.; wave=632.8; theta=asin(wave/(2p))
                        if solver!==:mkl
                            p,wave,theta=Float32.((p,wave,theta))
                            a=(p,.5f0,500f0,1.457f0,1f0,1f0,1.457f0)
                        else
                            a=(p,.5,500.,1.457,1.,1.,1.457)
                        end
                        if kind===:paired
                            waves=collect(range(wave-10,wave+10;length=16))
                            angles=asin.(waves./(2p))
                        end
                        if kind===:single
                            r,t=fn(a...,wave,theta,N,k;kw...,opts...)
                        elseif solver===:mkl
                            pairs=[fn(a...,w,t0,N,k;kw...) for (w,t0) in zip(waves,angles)]
                            r,t=hcat(first.(pairs)...),hcat(last.(pairs)...)
                        else
                            r,t=fn(a...,waves,angles,N,k;kw...,opts...)
                        end
                    end
                    r,t
                end
                sync()=solver===:mkl || CUDA.synchronize()
                for v in versions, _ in 1:3
                    run(v);sync()
                end
                times=[Float64[],Float64[]]; alloc=[Int[],Int[]]
                for rep in 1:(repeat_slow ? 63 : kind===:grid ? 9 : 21), j in randperm(rng,2)
                    sync()
                    start=time_ns()
                    bytes=@allocated begin
                        run(versions[j]);sync()
                    end
                    push!(times[j],(time_ns()-start)/1e6)
                    push!(alloc[j],bytes)
                    println(raw,"$kind,$pol,$N,$nc,$solver,$(j==1 ? "old" : "new"),$rep,$(times[j][end]),$bytes")
                end
                old,new=map(v->map(Array,run(v)),versions)
                dr,dt=map((a,b)->maximum(abs,a-b),old,new)
                @assert max(dr,dt)<2e-5
                energies = map(versions) do version
                    r,t=map(Array,run(version;allorders=true))
                    dim=kind===:grid ? 3 : 1
                    maximum(abs, sum(Float64.(r).+Float64.(t);dims=dim).-1)
                end
                @assert all(isfinite,energies)
                for j in 1:2
                    v=times[j]; ver=j==1 ? "old" : "new"
                    println(summary,join((kind,pol,N,nc,solver,ver,minimum(v),median(v),
                        quantile(v,.25),quantile(v,.75),median(alloc[j]),dr,dt,energies[j]),","))
                end
                flush(summary);flush(raw)
            end
        end
      end
    end
end
sweep()
