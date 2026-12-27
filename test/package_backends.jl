using Test, SimpleRCWA1D
if Sys.isapple()
    using AppleAccelerate, Metal
    cpu, gpu = backend(:apple), backend(:metal)
else
    using MKL, CUDA
    cpu, gpu = backend(:mkl), backend(:cuda)
end
@testset "Installed package extensions" begin
    @test pkgversion(SimpleRCWA1D) == v"1.2.1"
    for name in (:rcwa_TE_grid,:rcwa_TM_grid)
        args=(604:4:620,304:4:320,.3,1.457,1.,1.,1.457,632.8,15)
        kw=(;Nc=5,orders=-2:2)
        ref=getfield(SimpleRCWA1D,name)(args...;kw...)
        for (m,opt) in ((cpu,(;)),(gpu,(;eigensolver=:jacobi)))
            r,t=getfield(m,name)(args...;kw...,opt...)
            @test size(r)==size(t)==(5,5,5)
            @test maximum(abs,Array(r)-ref[1]) < 2e-5
            @test maximum(abs,Array(t)-ref[2]) < 2e-5
        end
    end
end
