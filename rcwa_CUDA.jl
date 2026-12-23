if !isdefined(@__MODULE__, :RCWA_CUDA)
    Base.include(@__MODULE__, joinpath(@__DIR__, "cuda", "cuda.jl"))
end
Base.include(@__MODULE__, joinpath(@__DIR__, "common", "compat.jl"))
_rcwa_compat!(@__MODULE__, RCWA_CUDA)
