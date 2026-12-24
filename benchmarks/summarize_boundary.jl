using Statistics
root = joinpath(@__DIR__,"results_external_rcwa")
groups = Dict{String,Dict{String,Float64}}()
for line in readlines(joinpath(root,"boundary.csv"))[2:end]
    row = split(line,',')
    g = get!(groups,join(row[1:4],","),Dict{String,Float64}())
    g[row[5]] = parse(Float64,row[6])
    g[row[5]*"_bytes"] = parse(Float64,row[9])
end
function metrics(g)
    A,B,C,D = (g[k] for k in ("etm_both","etm_one","direct_both","direct_one"))
    gap = g["etm_total"]-g["local_total"]
    dim = (A-B+C-D)/2
    direct = (A-C+B-D)/2
    @assert gap>0 && A>D && isapprox(dim+direct,A-D)
    solves = g["etm_solves_both"]-g["direct_solve_one"]
    toe = g["toe_external"]-g["toe_local"]
    reuse = g["fresh_one"]-g["reuse_one"]
    (gap_ms=gap,dimension_pct=100dim/gap,direct_pct=100direct/gap,
     boundary_pct=100*(A-D)/gap,dimension_in_boundary_pct=100dim/(A-D),
     solve_in_boundary_pct=100solves/(A-D),solve_pct=100solves/gap,
     toe_pct=100toe/gap,reuse_pct=100reuse/gap,reuse_in_lu_pct=100reuse/g["fresh_one"],
     allocated_drop_pct=100*(1-g["reuse_one_bytes"]/g["fresh_one_bytes"]),
     cached_vendor_pct=100*(g["etm_cached"]-D)/gap)
end
open(joinpath(root,"boundary_contributions.csv"),"w") do io
    rows=sort(collect(keys(groups)))
    names=keys(metrics(groups[first(rows)]))
    println(io,"p,N,angle,pol,",join(names,","))
    for key in rows
        println(io,key,",",join(values(metrics(groups[key])),","))
    end
    for n in ("15","40","all")
        chosen=filter(k->n=="all" || split(k,',')[2]==n,rows)
        println(n, " ", [k=>round(mean(metrics(groups[i])[k] for i in chosen);digits=3) for k in names])
    end
end
