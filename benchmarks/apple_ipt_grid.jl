using Metal,LinearAlgebra,Statistics,Random
include("../apple/metal.jl")
include("../apple/accelerate.jl")
const G=RCWA_Metal
const C=RCWA_Appl
const OUT=mkpath(joinpath(@__DIR__,"results_apple_pr8"))
BLAS.set_num_threads(1)
function solve(n,c,solver)
    p,d=collect(Float32,604:1000),collect(Float32,304:700)
    w=632.8f0
    a=asin.(w ./ (2f0 .* p))
    H=G.te_scan_matrices(1f0,.3f0,1.457f0,1f0,1f0,w ./ p,a,n)
    vals,V,flags=G._metal_eigen(H,2c+1,n+1-c:n+1+c;ipt=solver!=:jacobi,
        adaptive=solver==:adaptive,return_status=true)
    o=min(c,2)
    G._grid_propagate(p,d,1f0,1.457f0,w,a,n,c,vals,V,nothing,collect(-o:o),G._grid_auto_batch(length(p)*length(d),c)),flags
end
function run(io)
    rng=MersenneTwister(815)
    println(io,"N,Nc,solver,iteration,ms,accepted,fallback,max_error")
    for n in (15,40), c in (1,3,5,7,9)
        o=min(c,2)
        ref=C.rcwa_TE_grid(604:1000,304:700,.3,1.457,1.,1.,1.457,632.8,n;Nc=c,orders=-o:o)
        solvers=[:jacobi,:legacy,:adaptive]
        errors=Dict()
        for s in solvers
            v,flags=solve(n,c,s)
            errors[s]=maximum(map((x,y)->maximum(abs,x-y),map(Array,v),ref))
            @assert isfinite(errors[s])
        end
        for i in 1:9,s in shuffle(rng,solvers)
            Metal.synchronize()
            t=time_ns()
            v,f=solve(n,c,s)
            Metal.synchronize()
            ms=(time_ns()-t)/1e6
            println(io,join((n,c,s,i,ms,s==:jacobi ? "" : count(iszero,f),s==:jacobi ? "" : sum(f),errors[s]),","))
        end
        flush(io)
    end
end
open(run,joinpath(OUT,"ipt_grid.csv"),"w")
