using Test, LinearAlgebra

module WorkerGridCPU
include(joinpath(@__DIR__, "..", Sys.isapple() ? "rcwa_appl.jl" : "rcwa_MKL.jl"))
end
const WorkerGrid = Sys.isapple() ? WorkerGridCPU.RCWA_Appl : WorkerGridCPU.RCWA_MKL

@testset "CPU grid worker selection" begin
    choose = WorkerGrid._cpu_grid_workers
    pool = Threads.nthreads(:default)
    @test choose(1, 4000, 40, 3) == 1
    @test choose(2, 2, 1, 0) == 1
    @test choose(3961, 3961, 40, 3) == min(pool,3961)
    @test choose(3, 10000, 40, 3) == min(pool, 3)
end

@testset "Reused boundary LU storage" begin
    pivots = Vector{LinearAlgebra.BlasInt}(undef,2)
    for A in (ComplexF64[0 1;1 2],ComplexF64[2 im;1 3])
        b = ComplexF64[1,2im]
        expected = A \ b
        WorkerGrid._grid_lu_solve!(A,b,pivots)
        @test b ≈ expected
    end
    @test_throws SingularException WorkerGrid._grid_lu_solve!(
        zeros(ComplexF64,2,2),ones(ComplexF64,2),pivots)
    @test_throws ArgumentError WorkerGrid._grid_lu_solve!(
        ComplexF64[NaN 1;1 1],ones(ComplexF64,2),pivots)
end

@testset "CPU grid worker equivalence" begin
    old_blas = BLAS.get_num_threads()
    periods = collect(range(1.1, 1.5; length=9))
    depths = collect(range(0.0, 0.3; length=13))
    args = (periods, depths, 0.37, 1.65, 1.1, 1.0, 1.2, 0.71, 5)
    maxworkers = Threads.nthreads(:default)
    for nc in (0, 3, 5), factor in (:te, :li, :strict, :direct_p)
        fn = factor === :te ? WorkerGrid.rcwa_TE_grid : WorkerGrid.rcwa_TM_grid
        kw = factor === :te ? (;) : (; factorization=factor)
        opts = (; Nc=nc, orders=-nc:nc, incidence=:littrow)
        ref = fn(args...; opts..., kw..., workers=1)
        for w in (:auto, Int32(1), min(2, maxworkers))
            result = fn(args...; opts..., kw..., workers=w)
            @test all(isapprox(a,b; rtol=1e-10, atol=1e-12) for (a,b) in zip(result,ref))
        end
        default = fn(args...; opts..., kw...)
        @test all(isapprox(a,b; rtol=1e-10, atol=1e-12) for (a,b) in zip(default,ref))
    end
    fn = WorkerGrid.rcwa_TE_grid
    # Enough work to exercise multiple default tasks per simultaneous call.
    wide = (periods,collect(range(0.,.3;length=256)),args[3:end]...)
    ref = fn(wide...; Nc=3, workers=1)
    a = Threads.@spawn fn(wide...; Nc=3, workers=:auto)
    b = Threads.@spawn fn(wide...; Nc=3, workers=:auto)
    for result in (fetch(a), fetch(b))
        @test all(isapprox(x,y; rtol=1e-10, atol=1e-12) for (x,y) in zip(result,ref))
    end
    for w in (0, -1, 1.5, :bad, Threads.nthreads()+1)
        @test_throws ArgumentError fn(args...; Nc=3, workers=w)
    end
    @test BLAS.get_num_threads() == old_blas
end
