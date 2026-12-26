# julia --project=. --threads=1 benchmarks/windows_pr7_ipt.jl
# Instrument a private copy of the CPU IPT implementation. Production code
# and all acceptance thresholds remain unchanged.
using LinearAlgebra
include("../cpu/mkl.jl")

module IPTDiagnostic
using LinearAlgebra
const reason = Ref(:not_run)
end

function load_diagnostic()
    src = replace(read(joinpath(@__DIR__,"..","cpu","ipt.jl"),String),"\r\n"=>"\n")
    rules = [
        "fallback() = begin" => "fallback(why=:unspecified) = begin\n        reason[] = why",
        "(k == n || n < 9 || maxiter == 0) && return fallback()" =>
        "(k == n || n < 9 || maxiter == 0) && return fallback(:small_or_full_or_disabled)",
        "k >= n && return fallback()" => "k >= n && return fallback(:paired_full)",
        "b-a > 8eps(T)*max(one(T),abs(a),abs(b)) || return fallback()" =>
        "b-a > 8eps(T)*max(one(T),abs(a),abs(b)) || return fallback(:anchor_tie)",
        "smallest > eps(T)*max(one(T),abs(mu)) || return fallback()" =>
        "smallest > eps(T)*max(one(T),abs(mu)) || return fallback(:denominator)",
        "isfinite(residual2) || return fallback()" => "isfinite(residual2) || return fallback(:nonfinite)",
        "err <= tol && previous < v-err || return fallback()" =>
        "err <= tol && previous < v-err || return fallback(err <= tol ? :separation : :residual)",
        "previous < edge && norm(X'*X-I) <= 10tol || return fallback()" =>
        "previous < edge && norm(X'*X-I) <= 10tol || return fallback(previous < edge ? :orthogonality : :spectral_bound)",
        "    fallback()\nend" => "    fallback(:iteration_limit)\nend",
        "        return requested == k ? (vals,X,true)" =>
        "        reason[] = :accepted\n        return requested == k ? (vals,X,true)"
    ]
    for (old,new) in rules
        occursin(old,src) || error("IPT source changed: missing instrumentation anchor")
        src=replace(src,old=>new;count=1)
    end
    Base.include_string(IPTDiagnostic,src,"cpu_ipt_diagnostic.jl")
end

load_diagnostic()
function main()
    BLAS.set_num_threads(1)
    lit=asin(632.8/1200)
    scenarios=[("N$(N)_$(t==lit ? :lit : :oblique)",-N,N,(600.,.5,1.457,1.,1.,1.457,632.8,t))
               for N in (10,15,25,40) for t in (lit,deg2rad(20.))]
    append!(scenarios,[(name,lo,hi,(600.,.5,nr,1.,1.,1.457,632.8,t))
        for (name,lo,hi,nr,t) in (("normal",-15,15,1.457,0.),
        ("negative_littrow",-40,40,1.457,-lit),("asymmetric",-7,8,1.457,lit),
        ("near",-15,15,1.0000001,0.),("weak",-15,15,1.000001,lit),("uniform",-15,15,1.,.1),("high",-15,15,3.4,.1))])
    append!(scenarios,[("negative_littrow_N$(N)",-N,N,(600.,.5,1.457,1.,1.,1.457,632.8,-lit))
                        for N in (10,15,25)])
    out=mkpath(joinpath(@__DIR__,"results_windows_pr7"))
    open(joinpath(out,"cpu_ipt.csv"),"w") do io
        println(io,"case,lo,hi,k,precision,accepted,reason,eigen_delta")
        for (name,lo,hi,a) in scenarios, T in (Float32,Float64)
            p,f,nr,ng,n1,_,w,t=T.(a)
            H=RCWA_MKL._te_mode_operator(p,f,nr,ng,n1,w,t,lo:hi)
            n=hi-lo+1
            for k in sort(unique(filter(k->k<n,[1,2,3,4,5,7,11,15,19])))
                ref,_,accepted=RCWA_MKL._ipt_te_modes(H,k)
                IPTDiagnostic.reason[]=:not_run
                v,_,diagnostic=IPTDiagnostic._ipt_te_modes(H,k)
                accepted==diagnostic || error("IPT acceptance changed at $name $T $k")
                @assert ref == v
                println(io,join((name,lo,hi,k,T,accepted,IPTDiagnostic.reason[],
                                 maximum(abs,v-ref)),","))
            end
            flush(io)
        end
    end
end
abspath(PROGRAM_FILE)==(@__FILE__) && main()
