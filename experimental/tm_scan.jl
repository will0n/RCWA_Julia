# Compatibility include for scripts using the previous file layout.
if !isdefined(@__MODULE__, :fast_rcwa_TM_scan)
    Base.include(@__MODULE__, joinpath(@__DIR__, "../cuda/tm_solver.jl"))
end
