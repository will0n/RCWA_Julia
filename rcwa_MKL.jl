if !isdefined(@__MODULE__, :RCWA_MKL)
    Base.include(@__MODULE__, joinpath(@__DIR__, "cpu", "mkl.jl"))
end
Base.include(@__MODULE__, joinpath(@__DIR__, "common", "compat.jl"))
_rcwa_compat!(@__MODULE__, RCWA_MKL)
