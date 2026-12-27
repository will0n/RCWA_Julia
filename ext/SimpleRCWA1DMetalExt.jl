module SimpleRCWA1DMetalExt
import SimpleRCWA1D
include("../apple/metal.jl")
const solver = RCWA_Metal
SimpleRCWA1D.RCWA_Metal._solver() = solver
end
