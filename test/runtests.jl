using Test, SimpleRCWA1D

@testset "SimpleRCWA1D package" begin
    @test backend(:cpu) === SimpleRCWA1D
    @test_throws ArgumentError backend(:unknown)
    @test_throws ArgumentError backend(:mkl)
    @test_throws ArgumentError backend(:cuda)
    @test_throws ArgumentError backend(:apple)
    @test_throws ArgumentError backend(:metal)
    for ns in (RCWA_MKL, RCWA_CUDA, RCWA_Appl, RCWA_Metal)
        @test_throws ArgumentError ns.rcwa_TE_grid()
    end
    p, λ = 600., 632.8
    θ = asin(λ/(2p))
    for (solve,grid,modes) in ((rcwa_TE,rcwa_TE_grid,modes_TE),(rcwa_TM,rcwa_TM_grid,modes_TM))
        r,t=solve(p,0.5,500.,1.457,1.,1.,1.457,λ,θ,15)
        @test length(r)==length(t)==31
        @test sum(r)+sum(t) ≈ 1 atol=1e-9
        R,T=grid([p],[500.],0.5,1.457,1.,1.,1.457,λ,15;orders=-2:2)
        @test R[1,1,:] ≈ r[14:18] atol=1e-9
        @test T[1,1,:] ≈ t[14:18] atol=1e-9
        q,W=modes(p,0.5,1.457,1.,1.,1.457,λ,θ,-15,15;nmodes=7)
        @test length(q)==7
        @test size(W)==(31,7)
    end
end
