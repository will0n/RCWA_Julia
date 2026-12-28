using SimpleRCWA1D, AppleAccelerate, Metal, LinearAlgebra, Statistics, Random
const directA=backend(:apple)
const directG=backend(:metal)
const out=joinpath(@__DIR__,"results_apple_package")
const rng=MersenneTwister(10)
BLAS.set_num_threads(1)

# Supplemental paired measurement only. Primary C and D run in separate processes.
function audit(io,raw,key,a::F,b::H,gpu) where {F,H}
    rt(f)=Core.Compiler.return_type(f,Tuple{})
    ra,rb=rt(a),rt(b)
    @assert ra==rb
    for _ in 1:3
        a();b();gpu && Metal.synchronize()
    end
    timing=zeros(41,2)
    alloc=zeros(Int,41,2)
    for i in axes(timing,1),j in randperm(rng,2)
        gpu && Metal.synchronize()
        t=@timed begin
            if j==1
                a()
            else
                b()
            end
            gpu && Metal.synchronize()
        end
        timing[i,j]=t.time*1e6
        alloc[i,j]=t.bytes
        println(raw,join((key,i,j,timing[i,j],t.bytes),","))
    end
    println(io,join((key,ra==rb,isconcretetype(ra),median(timing;dims=1)...,
        Int.(median(alloc;dims=1))...),","))
end
function jobs(io,raw)
    println(raw,"test,round,route_1_direct_2_namespace,us,bytes")
    println(io,"test,same_inference,concrete,direct_us,namespace_us,direct_bytes,namespace_bytes")
    a=(600.,.5,500.,1.457,1.,1.,1.457,632.8,asin(632.8/1200))
    m=Float32.(a)
    x=(604:4:700,304:4:400,.3,1.457,1.,1.,1.457,632.8,40)
    y=(m[1:2]...,m[4:end]...,-40,40)
    audit(io,raw,:apple_te,()->directA.rcwa_TE(a...,15),()->RCWA_Appl.rcwa_TE(a...,15),false)
    audit(io,raw,:apple_tm,()->directA.fast_rcwa_TM(a...,40,3;factorization=:li),
          ()->RCWA_Appl.fast_rcwa_TM(a...,40,3;factorization=:li),false)
    audit(io,raw,:apple_grid,()->directA.rcwa_TE_grid(x...;Nc=3),
          ()->RCWA_Appl.rcwa_TE_grid(x...;Nc=3),false)
    audit(io,raw,:metal_te,()->directG.rcwa_TE(m...,15),()->RCWA_Metal.rcwa_TE(m...,15),true)
    audit(io,raw,:metal_mode,()->directG.modes_TE(y...;nmodes=7,eigensolver=:ipt),
          ()->RCWA_Metal.modes_TE(y...;nmodes=7,eigensolver=:ipt),true)
    audit(io,raw,:metal_grid,()->directG.rcwa_TE_grid(x...;Nc=3,eigensolver=:ipt),
          ()->RCWA_Metal.rcwa_TE_grid(x...;Nc=3,eigensolver=:ipt),true)
    audit(io,raw,:metal_tm,()->directG.rcwa_TM_grid(x...;Nc=3,eigensolver=:jacobi),
          ()->RCWA_Metal.rcwa_TM_grid(x...;Nc=3,eigensolver=:jacobi),true)
end
open(joinpath(out,"forward.csv"),"w") do io
    open(raw->jobs(io,raw),joinpath(out,"forward_raw.csv"),"w")
end
function acceptance(io)
    println(io,"test,Nc_or_k,total,accepted,fallback,reason")
    a=(600.,.5,1.457,1.,1.,1.457,632.8,asin(632.8/1200))
    for maxiter in (12,0)
        q,W,f,stats=RCWA_Metal.modes_TE(Float32.(a)...,-40,40;nmodes=7,eigensolver=:ipt,
            return_status=true,return_stats=true,maxiter)
        @assert q isa MtlArray && W isa MtlArray
        println(io,join(("modes_$maxiter",7,1,1-sum(f),sum(f),only(stats.reasons)),","))
    end
    host=directA.HostModes
    H=host._te_mode_operator(a[1:5]...,a[7:8]...,-40:40)
    accepted=last(host._ipt_te_modes(H,7))
    println(io,"apple_modes,7,1,$(Int(accepted)),$(Int(!accepted)),checked")
    p=collect(Float32,604:1000)
    a1=asin.(632.8f0 ./ (2f0 .* p))
    waves=collect(range(610f0,680f0;length=128))
    for (name,f,w,t,cs) in ((:grid,.3f0,632.8f0 ./ p,a1,(3,)),
                              (:scan,.5f0,waves,fill(Float32(a[end]),128),(3,)),
                              (:point,.5f0,[632.8f0],[Float32(a[end])],(3,5,9)))
        A=RCWA_Metal.te_scan_matrices(name==:grid ? 1f0 : 600f0,f,1.457f0,1f0,1f0,w,t,40)
        for c in cs
            vals,V,flags,stats=directG._metal_eigen(A,2c+1,41-c:41+c;ipt=true,adaptive=name==:grid,
                                                   return_status=true,return_stats=true)
            println(io,join((name,c,length(flags),count(iszero,flags),sum(flags),
                join(sort(["$k=$v" for (k,v) in stats.counts]),"|")),","))
        end
    end
end
open(acceptance,joinpath(out,"ipt.csv"),"w")
