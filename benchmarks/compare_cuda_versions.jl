# Compare the outputs of two cuda_versions.jl runs without loading GPU packages.
using SHA
function compare_versions(dir)
    root = joinpath(@__DIR__, "results_cuda_versions")
    function load_run(v)
        rows = readlines(joinpath(root,v,"summary.csv"))[2:end]
        bytes = read(joinpath(dir,"cuda_"*replace(v,'.'=>'_')*".bin"))
        @assert "bin_sha256="*bytes2hex(sha256(bytes)) in readlines(joinpath(root,v,"environment.txt"))
        return rows, reinterpret(Float32,bytes)
    end
    a,x = load_run("5.11.3")
    b,y = load_run("6.3.1")
    @assert length(a)==length(b)==27
    open(joinpath(root,"comparison.csv"),"w") do io
        println(io,"case,pol,N,Nc,solver,v5_us,v6_us,speedup,ref5,ref6,DR_diff,DT_diff")
        for (i,j) in zip(a,b)
            u,v = split(i,','),split(j,',')
            @assert u[1:5]==v[1:5] && u[11:12]==v[11:12]
            offset,n = div(parse(Int,u[11]),4),div(parse(Int,u[12]),8)
            diff(k) = maximum(abs,x[k+1:k+n]-y[k+1:k+n])
            err(r) = maximum(parse.(Float64,r[9:10]))
            ratio = parse(Float64,u[6])/parse(Float64,v[6])
            println(io,join((u[1:5]...,u[6],v[6],ratio,err(u),err(v),diff(offset),diff(offset+n)),","))
        end
    end
end
compare_versions(only(ARGS))
