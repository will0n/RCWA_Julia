module SimpleRCWA1DMKLExt
import SimpleRCWA1D
include("../cpu/mkl.jl")
const solver = RCWA_MKL
SimpleRCWA1D.RCWA_MKL._solver() = solver
end
