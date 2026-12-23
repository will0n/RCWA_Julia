# Compatibility include for scripts using the previous file layout.
if !isdefined(@__MODULE__, :te_lu_solve_kernel!)
    Base.include(@__MODULE__, joinpath(@__DIR__, "cuda/propagation.jl"))
end
