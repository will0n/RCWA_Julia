include("common.jl")
include("../../cpu/mkl.jl")
BLAS.set_num_threads(1)
function errors(z,pol)
    fn=pol==:TE ? RCWA_MKL.fast_rcwa_TE : RCWA_MKL.fast_rcwa_TM
    ref=fn(z.a...,z.n,z.n)
    @assert all(x->all(isfinite,x),ref)
    map(choices(z.n)) do c
        c==z.n && return 0.
        try
            d=err(fn(z.a...,z.n,c),ref)
            isfinite(d) ? d : Inf
        catch e
            e isa SingularException || rethrow()
            Inf
        end
    end
end
function main()
    train=sample_cases(92173,32)
    val=sample_cases(46281,8)
    @assert isempty(intersect([z.a for z in train],[z.a for z in val]))
    for (tag,cases) in (("train",train),("validation",val))
        open(joinpath(OUT,tag*".csv"),"w") do io
            println(io,"id,N,incidence,band,p,f,d,nr,ng,n1,n2,w,theta,base")
            for (id,z) in enumerate(cases)
                println(io,join((id,z.n,z.inc,z.band,z.a...,z.x[7]),","))
            end
        end
        for pol in (:TE,:TM)
            res=Vector{Vector{Float64}}(undef,length(cases))
            Threads.@threads :dynamic for i in eachindex(cases)
                res[i]=errors(cases[i],pol)
            end
            open(joinpath(OUT,"$(tag)_$(pol).csv"),"w") do io
                println(io,join(("id",("Nc$c" for c in CAND)...),","))
                for (id,z) in enumerate(cases)
                    lookup=Dict(zip(choices(z.n),res[id]))
                    println(io,join((id,(get(lookup,c,"") for c in CAND)...),","))
                end
            end
            println((tag,pol,length(res),sum(v->count(!isfinite,v),res)))
        end
    end
end
main()
