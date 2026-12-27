module SimpleRCWA1DAppleExt
import SimpleRCWA1D
include("../apple/accelerate.jl")
const solver = RCWA_Appl
SimpleRCWA1D.RCWA_Appl._solver() = solver
end
