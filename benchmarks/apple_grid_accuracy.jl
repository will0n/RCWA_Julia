using LinearAlgebra,Metal
include("../rcwa_appl.jl")
include("../rcwa_metal.jl")
const C=RCWA_Appl
const G=RCWA_Metal
const OUT=mkpath(joinpath(@__DIR__,"results_apple_pr8"))
BLAS.set_num_threads(1)
function check(io)
    ps,ds=604:1000,304:700
    a=(ps,ds,.3,1.457,1.,1.,1.457,632.8,40)
    kw=(;Nc=3,incidence=:littrow,orders=-2:2)
    rc,tc=C.rcwa_TE_grid(a...;kw...,workers=:auto)
    rg,tg=G.rcwa_TE_grid(a...;kw...,eigensolver=:jacobi,batch_size=:auto)
    r,t=Array(rg),Array(tg)
    @assert size(t)==size(tc)==(397,397,5)
    @assert size(transpose(t[:,:,3]))==(length(ds),length(ps))
    @assert max(maximum(abs,r-rc),maximum(abs,t-tc))<1e-5
    p=Float32.(ps)
    ang=asin.(632.8f0 ./ (2f0 .* p))
    rounded=(p,Float32.(ds),Float32.(a[3:8])...,40)
    delta(x,y)=map((l,h)->maximum(abs,l-h),x,y)
    println(io,"pol,solver,DR_trunc,DT_trunc,DR_input,DT_input,DR_impl,DT_impl,energy_full,energy_truncated")
    energy(v)=maximum(abs,sum(v[1]+v[2];dims=3).-1)
    for pol in (:TE,:TM)
        cpu=pol==:TE ? C.rcwa_TE_grid : C.rcwa_TM_grid
        gpu=pol==:TE ? G.rcwa_TE_grid : G.rcwa_TM_grid
        ref=cpu(a...;Nc=3)
        exact=cpu(a...;Nc=40)
        truncated=delta(map(x->x[:,:,2:6],ref),map(x->x[:,:,39:43],exact))
        inputs=cpu(rounded...;Nc=3,incidence=ang)
        for solver in (pol==:TE ? (:cpu,:jacobi,:ipt) : (:cpu,:jacobi))
            result=map(Array,gpu(a...;Nc=3,eigensolver=solver))
            row=(pol,solver,truncated...,delta(ref,inputs)...,delta(inputs,result)...,energy(exact),energy(ref))
            println(io,join(row,","))
        end
        GC.gc()
    end
    A=G.te_scan_matrices(1f0,.3f0,1.457f0,1f0,1f0,632.8f0 ./ p,ang,40)
    open(joinpath(OUT,"ipt.csv"),"w") do status
        println(status,"Nc,adaptive,n,accepted,fallback")
        for nc in (1,3,5,7,9),adaptive in (false,true)
            vals,V,flags=G._metal_eigen(A,2nc+1,41-nc:41+nc;ipt=true,adaptive,return_status=true)
            @assert all(isfinite,Array(vals)) && all(isfinite,Array(V))
            println(status,join((nc,adaptive,length(flags),count(iszero,flags),sum(flags)),","))
        end
    end
end
open(check,joinpath(OUT,"accuracy.csv"),"w")

# Locate maxima without constructing a second pair of full host arrays.
function locate(io,cache)
    ps,ds=604:.1:1000,304:.1:700
    println(io,"pol,field,period,depth,order,delta,away_from_cutoffs")
    for (pol,s) in ((:TE,:ipt),(:TM,:jacobi))
        fn=pol==:TE ? G.rcwa_TE_grid : G.rcwa_TM_grid
        r=fn(ps,ds,.3,1.457,1.,1.,1.457,632.8,40;Nc=3,orders=-2:2,eigensolver=s)
        Metal.synchronize()
        # In Littrow |kx|=|m-1/2| λ/p. Check both exterior media.
        cutoff=map(ps) do p
            any(abs(abs(m-.5)*632.8/n-p)<.11 for m in -3:3,n in (1.,1.457))
        end
        for (field,v) in zip(("R","T"),r)
            a=Array(v)
            worst=away=0.
            idx=1
            open(joinpath(cache,"$(pol)_$field.bin")) do file
                buf=zeros(length(ps))
                for i in 1:length(ps):length(a)
                    read!(file,buf)
                    @inbounds for j in eachindex(buf)
                        e=abs(buf[j]-a[i+j-1])
                        if e>worst
                            worst,idx=e,i+j-1
                        end
                        cutoff[j] || (away=max(away,e))
                    end
                end
                @assert eof(file)
            end
            i,j,k=Tuple(CartesianIndices(a)[idx])
            println(io,join((pol,field,ps[i],ds[j],k-3,worst,away),","))
        end
    end
end
isempty(ARGS) || open(io->locate(io,only(ARGS)),joinpath(OUT,"cutoffs.csv"),"w")

# Post-hoc diagnosis only. The two frozen TM policies differ in band 16.
function diagnose(io)
    ps,ds=976:1000,304:700
    a=(ps,ds,.3,1.457,1.,1.,1.457,632.8,40)
    opts=(;orders=-2:2,incidence=:littrow,factorization=:li)
    full=C.rcwa_TM_grid(a...;opts...)
    cut=C.rcwa_TM_grid(a...;Nc=30,opts...)
    gpu=map(Array,G.rcwa_TM_grid(a...;Nc=30,eigensolver=:jacobi,opts...))
    guard=map(Array,G.rcwa_TM_grid(a...;Nc=40,eigensolver=:jacobi,opts...))
    println(io,"period,depth,order,field,full64,cut30_64,metal30,metal40,truncation,implementation,total,guard")
    for j in 1:2
        err=abs.(gpu[j]-full[j])
        e,Imax=findmax(err)
        i,d,k=Tuple(Imax)
        x,y,z,h=map(v->v[j][Imax],(full,cut,gpu,guard))
        println(io,join((ps[i],ds[d],k-3,("DR","DT")[j],x,y,z,h,y-x,z-y,e,abs(h-x)),","))
    end
end
open(diagnose,joinpath(OUT,"tm_diagnosis.csv"),"w")
