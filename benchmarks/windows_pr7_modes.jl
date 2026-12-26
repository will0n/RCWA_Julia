# julia --project=. --threads=1 benchmarks/windows_pr7_modes.jl BASE693 BASE_DF
using LinearAlgebra, Statistics, Random, CUDA
length(ARGS)==2 || error("Pass the two baseline roots")
module Previous end
module Original end
Base.include(Previous,joinpath(abspath(ARGS[1]),"cpu","mkl.jl"))
Base.include(Previous,joinpath(abspath(ARGS[1]),"cuda","cuda.jl"))
Base.include(Original,joinpath(abspath(ARGS[2]),"cpu","mkl.jl"))
include("../cpu/mkl.jl")
include("../cuda/cuda.jl")
include("../test/apple_mode_reference.jl")

function run_modes()
    CUDA.functional() || error("CUDA required")
    CUDA.allowscalar(false)
    BLAS.set_num_threads(1)
    core=get(ENV,"PR7_CORE","0")=="1"
    rng=MersenneTwister(core ? 724 : 723)
    out=mkpath(joinpath(@__DIR__,"results_windows_pr7"))
    core && (out=mkpath(joinpath(out,"repeat")))
    open(joinpath(out,"modes.csv"),"w") do summary
      open(joinpath(out,"modes_raw.csv"),"w") do raw
        println(summary,"case,lo,hi,k,kind,backend,precision,solver,min_us,median_us,p25_us,p75_us,bytes,qerr,muerr,residual,column,orth,normal,cluster,status,rows,cols,location,eltype")
        println(raw,"case,lo,hi,k,kind,backend,precision,solver,round,us,bytes")
        lit=asin(632.8/1200)
        scenarios=[("N$(N)_$(t==lit ? :lit : :oblique)",-N,N,(600.,.5,1.457,1.,1.,1.457,632.8,t))
                   for N in (10,15,25,40) for t in (lit,deg2rad(20.))]
        append!(scenarios,[(name,lo,hi,(600.,.5,nr,1.,1.,1.457,632.8,t))
                for (name,lo,hi,nr,t) in (("normal",-15,15,1.457,0.),
                ("negative_littrow",-40,40,1.457,-lit),("asymmetric",-7,8,1.457,lit),
                ("near",-15,15,1.0000001,0.),("weak",-15,15,1.000001,lit),("uniform",-15,15,1.,0.1),
                ("high",-15,15,3.4,0.1))])
        for (case,lo,hi,a) in scenarios
          n=hi-lo+1
          ks=sort(unique(filter(k->k<=n,[1,2,3,4,5,7,11,15,19,n])))
          if core
              occursin(r"^N(15|40)_",case) || continue
              ks=[7,n]
          end
          for kind in (:te,:li,:strict,:direct_p), k in ks
            name=kind===:te ? :modes_TE : :modes_TM
            kw=kind===:te ? (;) : (;factorization=kind)
            jobs=Tuple{String,String,String,Bool,Function}[]
            for (tag,api,T,gpu) in (("mkl",RCWA_MKL,Float64,false),("mkl",RCWA_MKL,Float32,false),
                    ("prev_mkl",Previous.RCWA_MKL,Float64,false),("prev_mkl",Previous.RCWA_MKL,Float32,false),
                    ("cuda",RCWA_CUDA,Float32,true),("prev_cuda",Previous.RCWA_CUDA,Float32,true),
                    ("df",Original.RCWA_MKL,Float64,false),("df",Original.RCWA_MKL,Float32,false))
                tag=="df" && k!=n && continue
                for solver in (gpu ? (:cpu,:jacobi,:auto,:ipt) : (:cpu,:ipt))
                    solver===:ipt && (kind!==:te || k>19 || k==n || tag=="df" ||
                       (gpu && (iseven(n) || (iseven(k) && tag=="prev_cuda")))) && continue
                    opts = tag=="df" ? kw : (;kw...,nmodes=k,eigensolver=solver)
                    let fn=getfield(api,name), b=T.(a), opts=opts
                        push!(jobs,(tag,string(T),string(solver),gpu,()->fn(b...,lo,hi;opts...)))
                    end
                end
            end
            refs=Dict(T=>physical_reference(T.(a),lo,hi,kind) for T in (Float32,Float64))
            for (_,_,_,gpu,call) in jobs, _ in 1:3
                call()
                gpu && CUDA.synchronize()
            end
            times=[Float64[] for j in jobs]
            allocations=[Int[] for j in jobs]
            rounds = core ? 63 : 21
            for round in 1:rounds, j in randperm(rng,length(jobs))
                gpu,call=jobs[j][4:5]
                gpu && CUDA.synchronize()
                t=time_ns()
                bytes=@allocated begin
                    call()
                    gpu && CUDA.synchronize()
                end
                us=(time_ns()-t)/1000
                push!(allocations[j],bytes)
                push!(times[j],us)
                backend,prec,solver=jobs[j][1:3]
                println(raw,join((case,lo,hi,k,kind,backend,prec,solver,round,us,bytes),","))
            end
            for (j,(backend,prec,solver,gpu,call)) in enumerate(jobs)
                bytes=median(allocations[j])
                q,W=call()
                gpu && CUDA.synchronize()
                @assert size(W)==(n,k) && length(q)==k && (W isa CuArray)==gpu && (q isa CuArray)==gpu
                @assert eltype(W)==(prec=="Float32" ? Float32 : Float64)
                ref=refs[prec=="Float32" ? Float32 : Float64]
                qh=ComplexF64.(Array(q))
                Wh=Float64.(Array(W))
                # Full reference includes degenerate clusters crossing the cut.
                R=ref.A*Wh+Wh*Diagonal(qh.^2)
                Y=ref.A*Wh
                G=Wh'*ref.metric*Wh
                d=sqrt.(diag(G))
                orth=norm(G./(d*d')-I)
                normal=maximum(abs,diag(Wh'*ref.weight*Wh).-1)
                err=maximum(abs,qh.^2+ref.mu[1:k])
                qe=maximum(abs,qh-ref.q[1:k])
                col=maximum(i->norm(R[:,i])/max(norm(Y[:,i]),eps()),1:k)
                cluster=cluster_error(ref.V,Wh,ref.mu)
                status="not_ipt"
                if solver=="ipt"
                    if gpu
                        b=Float32.(a)
                        dev=backend=="cuda" ? RCWA_CUDA : Previous.RCWA_CUDA
                        H=dev.HostModes._te_mode_operator(
                            Float64.(b[1:5])...,Float64(b[7]),Float64(b[8]),lo:hi)
                        _,_,stats=dev.SmallTEEigen.ipt(CuArray(Float32.(H)),k+iseven(k),1:n;return_stats=true)
                        status=string(only(stats.reasons))
                    else
                        T=prec=="Float32" ? Float32 : Float64
                        host=backend=="mkl" ? RCWA_MKL : Previous.RCWA_MKL
                        H=host._te_mode_operator(T(a[1]),T(a[2]),T(a[3]),T(a[4]),
                                                     T(a[5]),T(a[7]),T(a[8]),lo:hi)
                        _,_,accepted=host._ipt_te_modes(H,k)
                        status=accepted ? "accepted" : "cpu_fallback"
                    end
                end
                @assert all(isfinite,(qe,err,norm(R),col,orth,normal,cluster))
                ts=times[j]
                println(summary,join((case,lo,hi,k,kind,backend,prec,solver,
                    minimum(ts),median(ts),quantile(ts,.25),quantile(ts,.75),bytes,qe,err,
                    norm(R)/max(norm(Y),eps()),col,orth,normal,cluster,status,n,k,gpu ? "device" : "host",eltype(q)),","))
            end
            flush(summary); flush(raw)
          end
        end
      end
    end
end
run_modes()
