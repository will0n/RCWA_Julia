# Verify exported data and frozen predictions without running the solvers.
include("fit.jl")
function records(name)
    rows=readlines(joinpath(OUT,name*".csv"))
    heads=Tuple(Symbol.(split(popfirst!(rows),',')))
    [NamedTuple{heads}(Tuple(split(line,','))) for line in rows]
end
number(x)=parse(Float64,x)
function checks()
    models=TOML.parsefile(joinpath(OUT,"frozen.toml"))
    cases=sample_cases(46281,8)
    @assert length(models)==6length(NS) && length(cases)==(LOCAL_FAMILY ? 256 : 480)
    train=sample_cases(92173,32)
    @assert isempty(intersect(getproperty.(train,:a),getproperty.(cases,:a)))
    for (tag,set,expected) in (("train",train,32),("validation",cases,8))
        if LOCAL_FAMILY
            @assert length(set)==(tag=="train" ? 1024 : 256)
            @assert all(z->!isinteger(z.a[1]) && !isinteger(z.a[3]),set)
        else
          for n in NS, inc in (:normal,:oblique,:positive,:negative,:cutoff), b in 1:3
            @assert count(z->z.n==n && z.inc==inc && z.band==b,set)==expected
          end
        end
        for pol in (:TE,:TM)
            errors=read_errors(tag,pol,set)
            @assert all(i->errors[i][set[i].n]==0 && all(isfinite,values(errors[i])),eachindex(set))
        end
    end
    tasks=records("gpu_tasks")
    @assert all(x->x.status=="ok" && isfinite(number(x.error)),tasks)
    @assert length(records("gpu_raw"))==5length(tasks)
    val=records("validation_summary")
    @assert length(val)==30
    for x in records("gpu_summary")
        s=only(filter(y->(y.pol,y.tol,y.method)==(x.pol,x.tol,x.method),val))
        @assert number(s.gpu_rate)==number(x.exceed_rate) && number(s.gpu_worst)==number(x.worst_error)
        @assert number(s.ms)≈number(x.mean_median_ms) && number(s.mean_Nc)≈number(x.mean_Nc)
    end
    g,raw=records("grid"),records("grid_raw")
    @assert length(g)==24
    for r in g
        trials=filter(x->x.pol==r.pol && x.plan==r.plan,raw)
        @assert length(trials)==5 && median(number.(getproperty.(trials,:ms)))==number(r.median_ms)
        periods=filter(x->x.tol==r.tol && x.method==r.method,records("periods_"*r.pol))
        @assert length(periods)==397 && mean(number.(getproperty.(periods,:Nc)))≈number(r.mean_Nc)
        @assert all(isfinite,number.((r.cpu_rate,r.cpu_worst,r.gpu_rate,r.gpu_worst,r.median_ms)))
    end
    println("Passed: strata, split, CPU references, GPU tasks, method summaries, grid batches.")
end
checks()
