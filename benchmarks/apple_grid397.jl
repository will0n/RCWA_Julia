using Metal, LinearAlgebra, Statistics, Random, TOML, AppleAccelerate
module Baseline end
Base.include(Baseline,joinpath(abspath(ARGS[1]),"apple/metal.jl"))
include("../apple/metal.jl")
include("../apple/accelerate.jl")
const OUT=mkpath(joinpath(@__DIR__,"results_apple_pr8"))
const RNG=MersenneTwister(397)
const G=RCWA_Metal
const C=RCWA_Appl
const pool=Threads.nthreads(:default)
function environment()
    sys(key)=readchomp(`sysctl -n $key`)
    env=Dict("baseline"=>"41a45e1","parent"=>"6dd565f","Julia"=>string(VERSION),
        "macOS"=>readchomp(`sw_vers -productVersion`),"AppleAccelerate"=>string(pkgversion(AppleAccelerate)),
        "Metal"=>string(pkgversion(Metal)),"CPU"=>sys("machdep.cpu.brand_string"),
        "P"=>sys("hw.perflevel0.physicalcpu"),"E"=>sys("hw.perflevel1.physicalcpu"),
        "RAM"=>sys("hw.memsize"),"pool"=>pool,"initial_blas"=>BLAS.get_num_threads(),
        "gpu"=>strip(only(filter(x->occursin("Total Number of Cores",x),readlines(`system_profiler SPDisplaysDataType`)))))
    open(io->TOML.print(io,env),joinpath(OUT,"environment.toml"),"w")
end
function lu_test(io)
    println(io,"n,rep,getrf_bytes,getrs_bytes,solver_bytes,pivot_written,residual")
    for n in (14,22,38,62)
        A=randn(RNG,ComplexF64,n,n)
        b=randn(RNG,ComplexF64,n)
        H=copy(A); v=copy(b)
        piv=zeros(LinearAlgebra.BlasInt,n)
        for i in 0:9
            copyto!(H,A);copyto!(v,b)
            a=@allocated LAPACK.getrf!(H,piv)
            d=@allocated LAPACK.getrs!('N',H,piv,v)
            copyto!(H,A);copyto!(v,b);fill!(piv,0)
            c=@allocated C._grid_lu_solve!(H,v,piv)
            err=norm(A*v-b)/norm(b)
            @assert all(>(0),piv) && err<1e-12
            i>0 && println(io,join((n,i,a,d,c,all(>(0),piv),err),","))
        end
    end
end
function grid(api,pol,N,nc,s,b;full=false,large=false)
    fn=pol==:TE ? api.rcwa_TE_grid : api.rcwa_TM_grid
    opts=pol==:TE ? (;) : (;factorization=:li)
    p,d=large ? (604:.1:1000,304:.1:700) : (604:1000,304:700)
    h=full ? nc : min(nc,2)
    fn(p,d,.3,1.457,1.,1.,1.457,632.8,N;Nc=nc,orders=-h:h,incidence=:littrow,
       eigensolver=s,batch_size=b,workers=api===C ? pool : 1,opts...)
end
function compare(raw,out,N,nc,pol,s)
    core=N==40 && nc==3
    batches=core ? Any[0,:auto,[2^i for i in 8:16]...] : Any[0,:auto,1024]
    run(b,full=false)=grid(b==0 ? Baseline.RCWA_Metal : G,pol,N,nc,s,b==0 ? 1024 : b;full)
    ref=grid(C,pol,N,nc,:cpu,1024)
    base=map(Array,run(0))
    times=zeros(9,length(batches)); bytes=similar(times)
    for j in eachindex(batches)
        run(batches[j]);Metal.synchronize()
    end
    for i in 1:9,j in randperm(RNG,length(batches))
        b=batches[j]
        Metal.synchronize()
        trial=@timed begin
            run(b)
            Metal.synchronize()
        end
        times[i,j]=trial.time*1000
        bytes[i,j]=trial.bytes
        println(raw,join((N,nc,pol,s,b,i,times[i,j],trial.bytes),","))
    end
    for (j,b) in enumerate(batches)
        v=map(Array,run(b))
        delta(x)=map((a,c)->maximum(abs,a-c),v,x)
        dr,dt=delta(base)
        @assert max(dr,dt)<2e-5
        r,t=map(Array,run(b,true))
        energy=maximum(abs,sum(Float64.(r).+Float64.(t);dims=3).-1)
        @assert isfinite(energy)
        a=times[:,j]
        println(out,join((N,nc,pol,s,b,minimum(a),median(a),quantile(a,.25),quantile(a,.75),
              Int(median(bytes[:,j])),dr,dt,delta(ref)...,energy),","))
    end
    flush(raw);flush(out)
    println((N,nc,pol,s),round.(median(times;dims=1);digits=2));flush(stdout)
end
function large(io)
    println(io,"pol,solver,seconds,bytes,DR_delta,DT_delta")
    for (pol,s) in ((:TE,:ipt),(:TM,:jacobi))
        grid(G,pol,40,3,s,:auto;large=true);Metal.synchronize();GC.gc()
        m=@timed begin
            y=grid(G,pol,40,3,s,:auto;large=true)
            Metal.synchronize()
            y
        end
        errors=map(m.value,("R","T")) do v,key
            open(joinpath(ARGS[2],"$(pol)_$key.bin")) do f
                a=Array(v)
                buf=zeros(1024^2)
                err=0.
                for i in 1:length(buf):length(a)
                    x=view(buf,1:min(length(buf),length(a)-i+1))
                    read!(f,x)
                    for j in eachindex(x)
                        err=max(err,abs(x[j]-a[i+j-1]))
                    end
                end
                @assert eof(f) && isfinite(err)
                err
            end
        end
        println(io,join((pol,s,m.time,m.bytes,errors...),","))
    end
end
environment()
BLAS.set_num_threads(1)
open(lu_test,joinpath(OUT,"lu.csv"),"w")
open(joinpath(OUT,"raw.csv"),"w") do raw
    open(joinpath(OUT,"summary.csv"),"w") do out
        println(raw,"N,Nc,pol,solver,batch_zero_is_old1024,round,ms,bytes")
        println(out,"N,Nc,pol,solver,batch_zero_is_old1024,min,median,p25,p75,bytes,DR_old,DT_old,DR_ref,DT_ref,energy")
        for pol in (:TE,:TM),s in (:cpu,:jacobi,:ipt)
            pol==:TM && s==:ipt && continue
            compare(raw,out,40,3,pol,s)
        end
        for (n,cs) in ((15,(3,5,9,15)),(40,(1,5,7,9,12,15))),c in cs,pol in (:TE,:TM)
            compare(raw,out,n,c,pol,pol==:TE && c<=9 ? :ipt : :jacobi)
        end
    end
end
length(ARGS)>1 && open(large,joinpath(OUT,"large.csv"),"w")
