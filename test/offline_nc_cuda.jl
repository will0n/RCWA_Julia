using Test, LinearAlgebra
include("../tools/calibrate_Nc.jl")
include("../tools/calibrate_cuda.jl")
using .NCCalibration, .NCCUDA
BLAS.set_num_threads(1)
@testset "CUDA offline calibration" begin
    args=(periods=(604.,1000.), depths=(304.,700.), nr=1.457, ng=1., n1=1.,
          n2=1.457, λ=632.8, f=0.3, N=5, mode=:quick)
    p=calibrate_Nc(;args...,tol=1e-3)
    @test_throws ArgumentError tune_cuda(p;validation_side=8)
    original=deepcopy(p)
    m=tune_cuda(p;validation_side=32)
    @test p==original
    for pol in (:TE,:TM)
        r=m["results"][string(pol)]
        @test r["validated"]
        @test r["holdout"][1]["failures"]==0
        @test predict_Nc(m,pol,800.,500.) in 2:5
    end
    z=calibrate_Nc(;args...,tol=1e-14,polarization=:TE)
    rejected=tune_cuda(z;validation_side=32)
    @test !rejected["results"]["TE"]["validated"]
    @test_throws ArgumentError predict_Nc(rejected,:TE,800.,500.)
end
