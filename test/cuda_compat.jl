using Test, CUDA
expected = VersionNumber(only(ARGS))
@test pkgversion(CUDA) == expected
CUDA.functional() || error("A functional CUDA device is required")
println("CUDA.jl ", pkgversion(CUDA), " on ", CUDA.name(CUDA.device()))
include("cuda_auto.jl")
@test GAuto._cublas === getfield(CUDA, expected.major == 5 ? :CUBLAS : :cuBLAS)
include("single_point.jl")
include("standalone_modes.jl")
include("tm.jl")
include("ipt.jl")
include("propagation.jl")
include("grid.jl")
