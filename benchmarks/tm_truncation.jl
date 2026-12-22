# Isolate the contribution of the field truncation Nc from that of the
# Fourier truncation N. No GPU or production solver is used in this check.
using LinearAlgebra, MKL
include(joinpath(@__DIR__, "..", "test", "tm_reference.jl"))

function tm_truncation()
    BLAS.set_num_threads(1)
    out = joinpath(@__DIR__,"results_tm")
    mkpath(out)
    open(joinpath(out,"truncation.csv"),"w") do io
        println(io,"nr,factorization,N,Nc,DR_vs_high_li,DT_vs_high_li,DR_vs_full_N,DT_vs_full_N")
        for nr in (1.65,3.5)
            args(n) = (1.0,.37,.21,nr,1.1,1.0,1.2,.71,.11,n)
            high = 512
            ref = tm_reference(args(high);Nc=high,factorization=:li)
            # All propagating orders in either medium are -1, 0, 1 here.
            orders = [m for m in -high:high if abs(sin(.11)-m*.71)<1.2]
            function delta(u,v)
                center(x) = (length(x)+1)÷2
                maximum(abs(u[center(u)+m]-v[center(v)+m]) for m in orders)
            end
            for f in (:strict,:li,:direct_p)
                full = tm_reference(args(40);Nc=40,factorization=f)
                for nc in (1,5,9,40)
                    y = nc == 40 ? full : tm_reference(args(40);Nc=nc,factorization=f)
                    diffs = (delta.(y,ref)...,delta.(y,full)...)
                    println(io,"$nr,$f,40,$nc,",join(diffs,","))
                end
            end
            low = tm_reference(args(256);Nc=256,factorization=:li)
            println(io,"$nr,li,256,256,",join(delta.(low,ref),","),",0,0")
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    tm_truncation()
end
