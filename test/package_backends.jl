using Test, SimpleRCWA1D
if Sys.isapple()
    using AppleAccelerate, Metal
    cpu, gpu = backend(:apple), backend(:metal)
    cpu_ns, gpu_ns = RCWA_Appl, RCWA_Metal
else
    using MKL, CUDA
    cpu, gpu = backend(:mkl), backend(:cuda)
    cpu_ns, gpu_ns = RCWA_MKL, RCWA_CUDA
end
@testset "Installed package extensions" begin
    @test pkgversion(SimpleRCWA1D) == v"1.2.2"
    for name in (:rcwa_TE_grid,:rcwa_TM_grid)
        args=(604:4:620,304:4:320,.3,1.457,1.,1.,1.457,632.8,15)
        kw=(;Nc=5,orders=-2:2)
        ref=getfield(SimpleRCWA1D,name)(args...;kw...)
        for (m,opt) in ((cpu,(;)),(gpu,(;eigensolver=:jacobi)),
                        (cpu_ns,(;)),(gpu_ns,(;eigensolver=:jacobi)))
            r,t=getfield(m,name)(args...;kw...,opt...)
            @test size(r)==size(t)==(5,5,5)
            @test maximum(abs,Array(r)-ref[1]) < 2e-5
            @test maximum(abs,Array(t)-ref[2]) < 2e-5
            if m === gpu || m === gpu_ns
                if Sys.isapple()
                    @test r isa Metal.MtlArray{Float32,3}
                    @test t isa Metal.MtlArray{Float32,3}
                else
                    @test r isa CUDA.CuArray{Float32,3}
                    @test t isa CUDA.CuArray{Float32,3}
                end
            else
                @test r isa Array
                @test t isa Array
            end
        end
    end
end
