# Compatibility include for scripts using the previous file layout.
if !isdefined(@__MODULE__, :fast_rcwa_TE_scan)
    Base.include(@__MODULE__, joinpath(@__DIR__, "../cuda/te_solver.jl"))
end
