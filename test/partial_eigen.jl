include(joinpath(@__DIR__,"small_eigen.jl"))
include(joinpath(@__DIR__,"..","experimental","partial_eigen.jl"))
using .PartialTEEigen

@testset "cuSOLVER subset interface" begin
    A,C = te_input()
    for k in (1,3,7,11,19)
        ws = SyevdxWorkspace(81,k)
        l,V = syevdx!(ws,A)
        check_syevdx(ws)
        D,W,lambda = Float64.(C),Float64.(Array(V)),Float64.(Array(l))
        @test ws.found[] == k
        @test size(W) == (81,k)
        @test issorted(lambda)
        @test Array(A) == C
        @test maximum(abs.(lambda-eigvals(Symmetric(D),1:k))) < 1e-4
        @test norm(W'W-I) < 1e-4
        # Library relative-accuracy check; the stricter absolute low-mode
        # residual gate is recorded separately in the benchmark CSV.
        @test norm(D*W-W*Diagonal(lambda))/(norm(D)*norm(W)) < 1e-5
    end
    @test_throws ArgumentError SyevdxWorkspace(81,0)
    @test_throws DimensionMismatch syevdx!(SyevdxWorkspace(81,3),CUDA.zeros(Float32,9,9))
end

@testset "Compact Jacobi schedule" begin
    for N in (0,4,40), Nc in 0:min(N,9)
        A,C = te_input(N)
        k,rows = 2Nc+1,(N+1-Nc):(N+1+Nc)
        old = JacobiWorkspace(2N+1,k,rows)
        compact = JacobiWorkspace(2N+1,k,rows;compact=true)
        jacobi!(old,A);jacobi!(compact,A)
        @test check_convergence(old) == check_convergence(compact)
        @test Array(old.values) == Array(compact.values)
        @test Array(old.vectors) == Array(compact.vectors)
        @test Array(A) == C
    end
end

@testset "Davidson full-space eigenpairs" begin
    cases = [("oblique",te_input()[1]),
        ("normal",te_input(;theta=0f0)[1]),
        ("high_contrast",te_input(;nr=3.5f0,ng=1f0,theta=.6f0)[1]),
        ("uniform",te_input(;nr=1.2f0,ng=1.2f0)[1]),
        ("cutoff_below",te_input(;wavelength=1.1946926f0*.9999f0)[1]),
        ("cutoff_above",te_input(;wavelength=1.1946926f0*1.0001f0)[1])]
    for (name,A) in cases, k in (1,3,5,7,9,11)
        original = Array(A)
        ws = DavidsonWorkspace(81,k)
        davidson!(ws,A)
        info = Array(ws.info)
        println("Davidson $name k=$k info=$info")
        @test info[1] == 0
        if info[1] != 0
            @test_throws ErrorException check_davidson(ws)
            continue
        end
        D,V,l = Float64.(original),Float64.(Array(ws.vectors)),Float64.(Array(ws.values))
        delta = maximum(abs.(l-eigvals(Symmetric(D),1:k)))
        residual = maximum(norm(D*V[:,j]-l[j]*V[:,j]) for j in 1:k)
        orth = norm(V'V-I)
        println("value_error=$delta residual=$residual orth=$orth")
        @test delta < 1e-4
        @test residual < 2e-4
        @test orth < 2e-4
        @test maximum(Array(ws.residuals)) <= 2f-5
        @test issorted(l)
        @test Array(A) == original
    end
    A,C = te_input()
    ws = DavidsonWorkspace(81,3)
    davidson!(ws,A;maxiter=1)
    @test_throws ErrorException check_davidson(ws)
    @test_throws ArgumentError DavidsonWorkspace(81,19)
    @test_throws ArgumentError davidson!(ws,A;tol=0)
    @test_throws DimensionMismatch davidson!(ws,CUDA.zeros(Float32,9,9))
    invalid = copy(C)
    invalid[1,1] = NaN32
    @test_throws ErrorException davidson(CuArray(invalid),3,40:42;maxiter=2)
end

@testset "RCWA candidate backends" begin
    for (name,nr,ng,theta,wavelength) in (
        ("oblique",1.65f0,1.1f0,.11f0,.71f0),
        ("normal",1.65f0,1.1f0,0f0,.71f0),
        ("high_contrast",3.5f0,1f0,.6f0,.71f0),
        ("cutoff_below",1.65f0,1.1f0,.11f0,1.1946926f0*.9999f0),
        ("cutoff_above",1.65f0,1.1f0,.11f0,1.1946926f0*1.0001f0)), Nc in 0:5
        args = (1f0,.37f0,.21f0,nr,ng,1f0,1.2f0,wavelength,theta,Int32(40))
        rref,tref = reference_rcwa(false,args;Nc=Nc)
        for (method,solver) in (("compact",(A,k,rows)->jacobi(A,k,rows;compact=true)),
                                 ("davidson",davidson))
            r,t = fast_rcwa_TE(args...,Int32(Nc);eigensolver=solver)
            r,t = Array(r),Array(t)
            delta = max(maximum(abs.(r-rref)),maximum(abs.(t-tref)))
            println("RCWA $name Nc=$Nc method=$method delta=$delta")
            @test r ≈ rref atol=2e-5 rtol=5e-4
            @test t ≈ tref atol=2e-5 rtol=5e-4
        end
    end
end
