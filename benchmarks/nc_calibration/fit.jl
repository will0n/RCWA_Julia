include("common.jl")
using TOML
function read_errors(tag,pol,cases)
    lines=readlines(joinpath(OUT,"$(tag)_$(pol).csv"))[2:end]
    @assert length(lines)==length(cases)
    map(eachindex(lines)) do i
        fields=split(lines[i],',')
        @assert parse(Int,fields[1])==i
        Dict(c=>parse(Float64,v) for (c,v) in zip(CAND,fields[2:end]) if !isempty(v))
    end
end
# Smallest candidate such that all tested larger candidates also pass.
function label(z,errors,tol)
    k=z.n
    for c in reverse(choices(z.n))
        (c<z.x[7] || errors[c]>tol) && break
        k=c
    end
    k
end
function bucket(n,c)
    c<=15 && return min(n,max(2,c))
    for hi in (19,25,30,32)
        c<=hi && return min(n,hi)
    end
    n
end
# Optimize the 95th percentile of the required count or extra margin.
function leaf(ids,y)
    q=sort(y[ids])[cld(95length(ids),100)]
    loss=sum(i->max(19*(y[i]-q),q-y[i]),ids)
    q,loss
end
function tree(ids,X,y,depth)
    q,loss=leaf(ids,y)
    node=Dict{String,Any}("q"=>q,"samples"=>length(ids))
    (loss==0 || depth==0 || length(ids)<48) && return node
    best=nothing
    for j in eachindex(FEATURES)
        order=sort(ids;by=i->X[i][j])
        for b in 1:15
            m=fld(length(ids)*b,16)
            24<=m<=length(ids)-24 || continue
            a,c=X[order[m]][j],X[order[m+1]][j]
            a<c || continue
            left,right=order[1:m],order[m+1:end]
            cost=last(leaf(left,y))+last(leaf(right,y))
            if cost<loss
                loss=cost
                best=(j,(a+c)/2,left,right)
            end
        end
    end
    isnothing(best) && return node
    j,t,l,r=best
    node["feature"]=j
    node["threshold"]=t
    node["left"]=tree(l,X,y,depth-1)
    node["right"]=tree(r,X,y,depth-1)
    node
end
cell(x)=1+(x[4]>.25)+(x[4]>.6)+3*((x[1]>1)+(x[1]>2))
key(pol,n,tol)=string(pol,"_",n,"_",tol)
function train()
    cases=sample_cases(92173,32)
    models=Dict{String,Any}()
    for pol in (:TE,:TM)
        data=read_errors("train",pol,cases)
        for n in NS, tol in TOLS
            ids=findall(z->z.n==n,cases)
            y=[label(cases[i],data[i],tol) for i in ids]
            X=[cases[i].x for i in ids]
            extra=[v-x[7] for (v,x) in zip(y,X)]
            allids=collect(eachindex(y))
            margin=first(leaf(allids,extra))
            table=map(1:9) do j
                subset=findall(x->cell(x)==j,X)
                length(subset)<16 ? margin : first(leaf(subset,extra))
            end
            models[key(pol,n,tol)]=Dict("fixed"=>first(leaf(allids,y)),"margin"=>margin,
                "table"=>table,"tree"=>tree(allids,X,extra,4))
        end
    end
    open(joinpath(OUT,"frozen.toml"),"w") do io
        TOML.print(io,models;sorted=true)
    end
end
function predict(model,n,x,method)
    method===:fixed && return model["fixed"]
    delta = if method===:margin
        model["margin"]
    elseif method===:table
        model["table"][cell(x)]
    elseif method===:tree
        node=model["tree"]
        while haskey(node,"feature")
            node=node[x[node["feature"]]<=node["threshold"] ? "left" : "right"]
        end
        node["q"]
    else
        error("unknown method")
    end
    bucket(n,x[7]+delta)
end
function validate()
    models=TOML.parsefile(joinpath(OUT,"frozen.toml"))
    cases=sample_cases(46281,8)
    open(joinpath(OUT,"predictions.csv"),"w") do io
        println(io,"pol,id,tol,method,N,Nc,cpu_error")
        for pol in (:TE,:TM)
            data=read_errors("validation",pol,cases)
            for tol in TOLS, method in METHODS, (id,z) in enumerate(cases)
                c=predict(models[key(pol,z.n,tol)],z.n,z.x,method)
                println(io,join((pol,id,tol,method,z.n,c,data[id][c]),","))
            end
        end
    end
end
if abspath(PROGRAM_FILE)==(@__FILE__)
    train()
    validate()
end
