# Optional solvers must live in the same module as te_scan_modes.
if isdefined(@__MODULE__, :RCWA_CUDA)
    if !isdefined(RCWA_CUDA, :PartialTEEigen)
        Base.include(RCWA_CUDA, joinpath(@__DIR__, "partial_solver.jl"))
    end
    if !isdefined(@__MODULE__, :PartialTEEigen)
        const PartialTEEigen = Base.invokelatest(getfield, RCWA_CUDA, :PartialTEEigen)
    end
elseif !isdefined(@__MODULE__, :PartialTEEigen)
    Base.include(@__MODULE__, joinpath(@__DIR__, "partial_solver.jl"))
end
