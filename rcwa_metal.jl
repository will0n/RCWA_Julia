if !isdefined(@__MODULE__, :RCWA_Metal)
    Base.include(@__MODULE__, joinpath(@__DIR__, "apple", "metal.jl"))
end
Base.include(@__MODULE__, joinpath(@__DIR__, "common", "compat.jl"))
_rcwa_compat!(@__MODULE__, RCWA_Metal)
