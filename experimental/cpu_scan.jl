# Compatibility include for scripts using the previous file layout.
if !isdefined(@__MODULE__, :CPUScan)
    Base.include(@__MODULE__, joinpath(@__DIR__, "../common/cpu_scan.jl"))
end
