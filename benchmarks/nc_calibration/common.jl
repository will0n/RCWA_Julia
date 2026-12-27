using Random, Statistics, LinearAlgebra
# An optional second experiment uses the same policies on the fixed material family.
const LOCAL_FAMILY=get(ENV,"NC_FAMILY","general")=="silica"
const OUT=mkpath(joinpath(@__DIR__,LOCAL_FAMILY ? "silica" : "results"))
const NS=LOCAL_FAMILY ? (40,) : (15,25,40,60)
const TOLS=(1e-3,1e-4,1e-5)
const METHODS=(:fixed,:margin,:table,:tree)
const CAND=[collect(2:15);19;25;30;32;40;60]
const FEATURES=(:period,:depth,:fill,:contrast,:shift,:cutoff,:base,:nr,:ng,:n2)
# Only allow the full spectrum beyond 32. At N=40 Jacobi uses row tiling for all 81 rows.
choices(n)=[c for c in CAND if c<=min(n,32) || c==n]
function features(a)
    p,f,d,r,g,n1,n2,w,t=a
    u=p/w
    s=abs(n1*sin(t))
    dist(x)=abs(x-round(x))
    delta=minimum(dist(u*(h+sign*s)) for h in (n1,n2) for sign in (-1,1))
    (u,d/w,f,abs(r^2-g^2)/(r^2+g^2),s,delta, floor(Int,u*(max(n1,n2,r,g)+s)),r,g,n2)
end
# Cross order, incidence and material strata; independent random geometries in each split.
function sample_cases(seed,reps)
    rng=MersenneTwister(seed)
    cases=NamedTuple[]
    if LOCAL_FAMILY
        bins=reps==32 ? 32 : 16
        for i in 0:bins-1, j in 0:bins-1
            p,d=(604+396*(i+rand(rng))/bins,304+396*(j+rand(rng))/bins)
            @assert !isinteger(p) && !isinteger(d)
            a=(p,.3,d,1.457,1.,1.,1.457,632.8,asin(632.8/(2p)))
            push!(cases,(n=40,inc=:positive,band=2,a=a,x=features(a)))
        end
        return cases
    end
    for n in NS, inc in (:normal,:oblique,:positive,:negative,:cutoff), band in 1:3, j in 1:reps
        g=1+rand(rng)
        r=1.1+2.9rand(rng)
        category()=1+(abs(r^2-g^2)/(r^2+g^2)>.25)+(abs(r^2-g^2)/(r^2+g^2)>.60)
        while category()!=band
            r=1.1+2.9rand(rng)
            g=1+rand(rng)
        end
        n1=j%2==0 ? 1. : 1+.55rand(rng)
        n2=j%3==0 ? r : 1+rand(rng)
        u=.2+2.8rand(rng)
        if inc in (:positive,:negative)
            u=max(.2,.51/n1)+(3-max(.2,.51/n1))*rand(rng)
            t=(inc==:positive ? 1 : -1)*asin(.5/(n1*u))
        elseif inc==:cutoff
            t=deg2rad(5+60rand(rng))
            h=(j%2==0 ? n1 : n2)+n1*sin(t)
            u=(rand(rng,ceil(Int,.201h):floor(Int,2.999h)) + (-1)^j*10.0^(-2-2rand(rng)))/h
        else
            t=inc==:normal ? 0. : deg2rad(140rand(rng)-70)
        end
        a=(u,.05+.9rand(rng),3rand(rng),r,g,n1,n2,1.,t)
        push!(cases,(;n,inc,band,a,x=features(a)))
    end
    cases
end
function err(rt,ref)
    maximum(zip(rt,ref)) do (x,y)
        h=(length(y)-length(x))÷2
        maximum(i->abs(y[i]-(1<=i-h<=length(x) ? x[i-h] : 0)),eachindex(y))
    end
end
