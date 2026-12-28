using Test, LinearAlgebra
include("../tools/calibrate_Nc.jl")
using .NCCalibration
BLAS.set_num_threads(1)
@testset "Offline calibration" begin
    args=(periods=(604.,1000.), depths=(304.,700.), nr=1.457, ng=1., n1=1.,
          n2=1.457, λ=632.8, f=0.3, N=5)
    for kw in ((;mode=:bad),(;polarization=:bad),(;tol=NaN),(;safety=0.),
               (;periods=(100.,200.)),(;orders=-6:6),(;depths=(2.,1.)))
        @test_throws ArgumentError calibrate_Nc(;args...,kw...)
    end
    for mode in (:quick,:standard,:strict)
        model=calibrate_Nc(;args...,mode)
        for pol in ("TE","TM")
            @test [5] in model["plans"][pol]
            @test all(p->all(k->2<=k<=5,p),model["plans"][pol])
        end
        @test_throws ArgumentError predict_Nc(model,:TE,604.,304.)
        mktempdir() do d
            path=save_calibration(joinpath(d,"p.toml"),model)
            @test load_calibration(path)==model
        end
        model["results"]=Dict("TE"=>Dict("validated"=>true,"selected"=>[3,4]))
        @test predict_Nc(model,:TE,604.,304.)==3
        @test predict_Nc(model,:TE,802.,500.)==4
        @test predict_Nc(model,:TE,1000.,700.)==4
        @test_throws ArgumentError predict_Nc(model,:TE,1001.,500.)
        @test_throws ArgumentError predict_Nc(model,:TE,800.,701.)
        model["results"]["TE"]["validated"]=false
        @test_throws ArgumentError predict_Nc(model,:TE,800.,500.)
    end
    @test collect(keys(calibrate_Nc(;args...,polarization=:TM)["plans"]))==["TM"]
end
