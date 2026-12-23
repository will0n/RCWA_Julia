# Compatibility include for scripts using the previous file layout.
if !isdefined(@__MODULE__, :SmallTEEigen)
    Base.include(@__MODULE__, joinpath(@__DIR__, "../cuda/eigen.jl"))
end
