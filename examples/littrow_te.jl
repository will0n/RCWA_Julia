# Run from the repository root:
#   julia --project=. --threads=auto examples/littrow_te.jl
#   julia --project=. --threads=auto examples/littrow_te.jl cuda
# On Apple Silicon, use --project=apple and pass appl or metal.
using LinearAlgebra
backend = isempty(ARGS) ? (Sys.isapple() ? "appl" : "mkl") : ARGS[1]
scripts = Dict("mkl"=>"rcwa_MKL.jl", "cuda"=>"rcwa_CUDA.jl",
               "appl"=>"rcwa_appl.jl", "metal"=>"rcwa_metal.jl")
include(joinpath(@__DIR__, "..", scripts[backend]))

periods = 604:4:1000
depths = 304:4:700
args = (periods, depths, 0.3, 1.457, 1.0, 1.0, 1.457, 632.8, 15)
opts = (; incidence=:littrow, orders=-2:2, workers=Threads.nthreads(),
          eigensolver=backend in ("cuda","metal") ? :jacobi : :cpu)
previous_threads = BLAS.get_num_threads()
try
    BLAS.set_num_threads(1)
    global DR, DT = rcwa_TE_grid(args...; opts...)
    global DRtm, DTtm = rcwa_TM_grid(args...; opts..., factorization=:li)
finally
    BLAS.set_num_threads(previous_threads)
end
println("Output axes (period, depth, order): ", size(DT))
println("TE zero-order transmission (%): ", extrema(100 .* Array(DT[:,:,3])))
println("TM zero-order transmission (%): ", extrema(100 .* Array(DTtm[:,:,3])))

# Optional, in a Julia session with Plots installed:
# using Plots
# contourf(depths, periods, 100 .* Array(DT[:,:,3]), xlabel="Depth (nm)",
#          ylabel="Period (nm)", colorbar_title="T0 (%)", levels=40)
