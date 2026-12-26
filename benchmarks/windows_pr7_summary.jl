# Aggregate already measured pairs. Run after windows_pr7_modes and windows_pr7_grid.
using Statistics
const out=joinpath(@__DIR__,"results_windows_pr7")
function rows(name)
    lines=readlines(joinpath(out,name*".csv"))
    header=Symbol.(split(popfirst!(lines),','))
    [NamedTuple{Tuple(header)}(Tuple(split(line,','))) for line in lines]
end
num(x)=parse(Float64,x)
function compare()
    allm=rows("modes")
    index=Dict((r.case,r.k,r.kind,r.backend,r.precision,r.solver)=>r for r in allm)
    @assert length(index)==length(allm)
    metrics=(:qerr,:muerr,:residual,:column,:orth,:normal,:cluster)
    open(joinpath(out,"modes_pairs.csv"),"w") do io
        println(io,"case,k,kind,backend,precision,solver,baseline,speedup,bytes_delta,max_metric_delta")
        for r in allm
            r.backend in ("cuda","mkl") || continue
            for base in ("prev_"*r.backend,"df")
                base=="df" && !(r.backend=="mkl" && r.solver=="cpu" && r.k==r.rows) && continue
                b=get(index,(r.case,r.k,r.kind,base,r.precision,r.solver),nothing)
                if b===nothing
                    @assert r.backend=="cuda" && r.solver=="ipt" && iseven(parse(Int,r.k))
                    continue
                end
                delta=maximum(abs(num(r[m])-num(b[m])) for m in metrics)
                base=="df" || @assert delta < 1e-12
                println(io,join((r.case,r.k,r.kind,r.backend,r.precision,r.solver,base,
                    num(b.median_us)/num(r.median_us),num(r.bytes)-num(b.bytes),delta),","))
            end
        end
    end
    g=rows("grid")
    @assert length(g)==246 && length(allm)==6840
    open(joinpath(out,"grid_pairs.csv"),"w") do io
        println(io,"case,pol,N,Nc,solver,old_ms,new_ms,speedup,bytes_delta,DR_diff,DT_diff,energy_old,energy_new")
        for i in 1:2:length(g)
            b,r=g[i],g[i+1]
            @assert b.version=="old" && r.version=="new" && Tuple(b)[1:5]==Tuple(r)[1:5]
            println(io,join((Tuple(b)[1:5]...,b.median_ms,r.median_ms,num(b.median_ms)/num(r.median_ms),
                num(r.bytes)-num(b.bytes),r.delta_DR,r.delta_DT,b.energy_error,r.energy_error),","))
        end
    end
end
compare()
