# Average each marginal time saving over all six orders of switching
# bit 1: one polarization, bit 2: real arithmetic, bit 4: symmetry.
using Statistics
root = joinpath(@__DIR__,"results_external_rcwa")
groups = Dict{String,Dict{String,Float64}}()
for line in readlines(joinpath(root,"ablation.csv"))[2:end]
    r = split(line,',')
    get!(groups,join(r[1:4],","),Dict{String,Float64}())[r[5]] = parse(Float64,r[6])
end
@assert length(groups)==16
open(joinpath(root,"contributions.csv"),"w") do io
    println(io,"p,N,angle,pol,dimension_pct,real_pct,symmetry_pct,eigen_share_of_total_pct")
    for key in sort(collect(keys(groups)))
        g = groups[key]
        t(i) = g[string(i)]
        function share(bit)
            saving = sum((t(i)-t(i|bit))*(i==0 || i==7-bit ? 2 : 1)/6
                         for i in 0:7 if i&bit==0)
            100*saving/(t(0)-t(7))
        end
        parts = share.((1,2,4))
        @assert isapprox(sum(parts),100)
        fraction = 100*(g["native_full"]-t(7))/(g["etm"]-g["local"])
        println(io,join((key,parts...,fraction),","))
    end
end
