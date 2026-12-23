if !isdefined(@__MODULE__, :RCWA_Appl)
    Base.include(@__MODULE__, joinpath(@__DIR__, "apple", "accelerate.jl"))
end
Base.include(@__MODULE__, joinpath(@__DIR__, "common", "compat.jl"))
_rcwa_compat!(@__MODULE__, RCWA_Appl)
