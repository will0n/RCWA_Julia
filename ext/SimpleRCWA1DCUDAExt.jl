module SimpleRCWA1DCUDAExt
import SimpleRCWA1D
include("../cuda/cuda.jl")
const solver = RCWA_CUDA
SimpleRCWA1D.RCWA_CUDA._solver() = solver
end
