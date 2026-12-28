module NCCalibration

using LinearAlgebra, Random, Statistics, TOML
include("../cpu/mkl.jl")
include("nc/physics.jl")

export calibrate_Nc, save_calibration, load_calibration, predict_Nc

"""
    calibrate_Nc(; periods, depths, nr, ng, n1, n2, λ, f, N=40,
                   polarization=(:TE,:TM), tol=1e-4, safety=0.9,
                   mode=:standard, orders=-2:2, seed=92173)

Generate physical-accuracy candidate plans using an MKL full-mode reference.
This step does not validate a GPU plan. The result is a portable dictionary
that can be saved with `save_calibration`.
"""
function calibrate_Nc(; periods, depths, nr, ng, n1, n2, λ, f, N::Integer=40,
                      polarization=(:TE,:TM), tol=1e-4, safety=0.9,
                      mode=:standard, orders=-2:2, seed::Integer=92173)
    range_pair(x, name) = begin
        length(x) == 2 || throw(ArgumentError("$name must contain two endpoints"))
        a,b = Float64.(collect(x))
        isfinite(a) && isfinite(b) && a < b || throw(ArgumentError("invalid $name range"))
        [a,b]
    end
    p = range_pair(periods, "periods")
    d = range_pair(depths, "depths")
    p[1] > 0 && d[1] >= 0 || throw(ArgumentError("periods must be positive and depths nonnegative"))
    nr,ng,n1,n2,λ,f,tol,safety = Float64.((nr,ng,n1,n2,λ,f,tol,safety))
    all(x->isfinite(x) && x>0,(nr,ng,n1,n2,λ,tol)) || throw(ArgumentError("invalid material, wavelength or tolerance"))
    isfinite(f) && 0<=f<=1 && isfinite(safety) && 0<safety<=1 || throw(ArgumentError("invalid fill or safety"))
    2<=N<=40 || throw(ArgumentError("expected 2 <= N <= 40"))
    λ < 2n1*p[1] || throw(ArgumentError("positive Littrow requires λ < 2n1*p"))
    mode in (:quick,:standard,:strict) || throw(ArgumentError("invalid calibration mode"))
    pols = polarization isa Symbol ? [polarization] : collect(polarization)
    !isempty(pols) && all(x->x in (:TE,:TM),pols) || throw(ArgumentError("invalid polarization"))
    os = collect(orders)
    !isempty(os) && all(x->x isa Integer && abs(x)<=N,os) || throw(ArgumentError("invalid orders"))
    c = Dict{String,Any}("periods"=>p, "depths"=>d, "nr"=>nr, "ng"=>ng,
        "n1"=>n1, "n2"=>n2, "lambda"=>λ, "f"=>f, "N"=>Int(N),
        "pols"=>unique(string.(pols)), "tol"=>tol, "safety"=>safety,
        "mode"=>string(mode), "orders"=>Int.(os), "seed"=>Int(seed))
    Dict{String,Any}("format"=>1, "config"=>c, "plans"=>physics(c))
end

function save_calibration(path, model)
    open(path,"w") do io
        TOML.print(io,model;sorted=true)
    end
    path
end

function load_calibration(path)
    model = TOML.parsefile(path)
    get(model,"format",nothing)==1 || throw(ArgumentError("unsupported calibration format"))
    model
end

"""Return the validated plan's Nc at a point inside the calibrated domain."""
function predict_Nc(model, pol, p, d)
    c = model["config"]
    c["periods"][1] <= p <= c["periods"][2] && c["depths"][1] <= d <= c["depths"][2] ||
        throw(ArgumentError("point outside calibrated range"))
    key = string(pol)
    haskey(get(model,"results",Dict()),key) || throw(ArgumentError("no device result for $key"))
    result = model["results"][key]
    get(result,"validated",false) === true || throw(ArgumentError("plan has not passed validation"))
    plan = result["selected"]
    isempty(plan) && throw(ArgumentError("empty plan"))
    plan[band(p,length(plan),c)]
end

end
