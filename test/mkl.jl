using Test, LinearAlgebra
include(joinpath(@__DIR__, "..", "rcwa_MKL.jl"))
const CPU_SOLVER_MKL = true
include("cpu_solver.jl")
