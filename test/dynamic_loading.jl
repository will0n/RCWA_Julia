using Test

# benchmarks/run.jl and benchmarks/n40_small_nc.jl load the CUDA source
# into Module(name), where the module-local include function is absent.
# Exercise the real TM loader and CPU assembly without launching a GPU.
@testset "TM loading in a dynamic benchmark module" begin
    target = Module(:SmallNcOptimized)
    Base.include_string(target, """
        using LinearAlgebra
        macro cuda(args...)
            :(error("GPU launch outside loader test"))
        end
    """)
    Base.include(target, joinpath(@__DIR__, "..", "experimental", "tm_scan.jl"))
    @test isdefined(target, :fast_rcwa_TM)
    setup = target._tm_setup(1f0, .37f0, 1.65f0, 1.1f0, 1f0, [.71f0], [.11f0],
                             4, 2, :cpu, :li, 1)
    vals, W = target._tm_cpu_modes(setup.geom, setup.params, setup.rows, 1)
    @test size(vals) == (5, 1) && all(isfinite, vals)
    @test size(W) == (5, 5, 1) && all(isfinite, W)
end
