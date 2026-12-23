# julia --project=apple -t4 benchmarks/apple_compare.jl
using Statistics, LinearAlgebra
module Appl
include("../rcwa_appl.jl")
end
module Mtl
include("../rcwa_metal.jl")
end
include("../test/reference_rcwa.jl")
include("../test/tm_reference.jl")

const geometry = (1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0)
const workers = min(4,Threads.nthreads())
const wavelengths = collect(range(.68f0,.74f0;length=512))
const incidence = fill(.11f0,512)

function pointwise(fn,w,a,N,k,nt)
    p = Float64.(geometry)
    r = Matrix{Float64}(undef,2k+1,length(w))
    t = similar(r)
    function chunk(idx)
        for i in idx
            x,y = fn(p...,view(w,i:i),view(a,i:i),N,k)
            x,y = vec(x),vec(y)
            r[:,i] = x
            t[:,i] = y
        end
    end
    if nt == 1 || length(w)==1
        chunk(eachindex(w))
    else
        @sync for part in Iterators.partition(eachindex(w),cld(length(w),nt))
            Threads.@spawn chunk(part)
        end
    end
    r,t
end

function gpu(fn,solver,w,a,N,k)
    map(Array,fn(geometry...,w,a,N,k;workers,eigensolver=solver))
end

function reference(pol,N,k,w,a)
    r = zeros(2k+1,length(w))
    t = similar(r)
    Threads.@threads for i in eachindex(w)
        args = (geometry...,w[i],a[i],N)
        r[:,i],t[:,i] = pol == :TE ? reference_rcwa(false,args;Nc=k) : tm_reference(args;Nc=k)
    end
    r,t
end

function timed(f)
    result = f()
    times = [(@elapsed f())*1000 for _ in 1:7]
    return result,median(times)
end
maxdiff(x,y) = maximum(maximum(abs,a.-b) for (a,b) in zip(x,y))
crop(x,k) = map(a->a[(size(a,1)÷2+1-k):(size(a,1)÷2+1+k),:],x)
columns(x,idx) = map(a->a[:,idx],x)
energy(x) = maximum(abs,sum(x[1]+x[2];dims=1).-1)

function bench(io,pol)
    te = pol == :TE
    cf = te ? Appl.fast_rcwa_TE : Appl.fast_rcwa_TM
    gf = te ? Mtl.fast_rcwa_TE : Mtl.fast_rcwa_TM
    truth = reference(pol,60,60,wavelengths,incidence)
    println(pol," N=60 full energy residual ",energy(truth))
    for N in (8,20,40), k in unique([2,5,8,N])
        L = k==5 ? 512 : 128
        idx = round.(Int,range(1,512;length=L))
        w,a = wavelengths[idx],incidence[idx]
        full = columns(crop(truth,k),idx)
        ref = reference(pol,N,k,w,a)
        for B in (1,8,32,128,512)
            B > L && continue
            ids = B==1 ? [L÷2] : round.(Int,range(1,L;length=B))
            ws,as = w[ids],a[ids]
            wd,ad,pd = Float64.(ws),Float64.(as),Float64.(geometry)
            cp,ct = timed(()->cf(pd...,wd,ad,N,k;workers))
            function record(name,x,ms)
                all(m->all(isfinite,m),x) || error("nonfinite output")
                println(io,join((pol,N,k,B,name,ms,maxdiff(x,cp),
                        maxdiff(x,columns(ref,ids)),maxdiff(x,columns(full,ids)),energy(x)),','))
            end
            record("appl64",cp,ct)
            record("appl64_singletons",timed(()->pointwise(cf,wd,ad,N,k,workers))...)
            record("appl64_serial",timed(()->cf(pd...,wd,ad,N,k;workers=1))...)
            record("appl32",timed(()->cf(geometry...,ws,as,N,k;workers))...)
            for s in (te ? (:cpu,:jacobi,:ipt) : (:cpu,:jacobi))
                s==:ipt && k>9 && continue
                record("metal_"*string(s),timed(()->gpu(gf,s,ws,as,N,k))...)
            end
            flush(io)
        end
        println(pol," N=",N," Nc=",k," done")
        flush(stdout)
    end
end

if "--convergence" in ARGS
    for pol in (:TE,:TM)
        R = reference(pol,60,60,wavelengths,incidence)
        S = reference(pol,80,80,wavelengths,incidence)
        println(pol," N=60 to N=80, max absolute difference = ",maxdiff(R,crop(S,60)))
    end
    exit()
end

println("Julia ",VERSION,", Metal ",pkgversion(Mtl.Metal),", workers=",workers)
open(joinpath(@__DIR__,"apple_refined.csv"),"w") do io
    println(io,"pol,N,Nc,points,backend,ms,max_vs_appl64,max_vs_same_order_te_or_li64,max_vs_full60_te_or_li64,max_energy_residual")
    bench(io,:TE)
    bench(io,:TM)
end
