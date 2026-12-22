include(joinpath(@__DIR__, "reference_rcwa.jl"))
include(joinpath(@__DIR__, "tm_reference.jl"))

# The historical fast TM routine crops W0 before applying the leading
# Cholesky blocks. Keep this independent reference separate from the CUDA
# implementation, which transforms in the full basis before cropping.
function historical_fast_tm_reference(args,nc)
    p,f,d,nr,ng,n1,n2,wave,theta = Float64.(args[1:9])
    N = Int(args[10]); n = 2N+1; k = 2nc+1
    function toe(a,b)
        c = [a*f+b*(1-f); [(a-b)*sinc(f*i)*f for i in 1:2N]]
        [c[abs(i-j)+1] for i in 1:n, j in 1:n]
    end
    E,P = toe(nr^2,ng^2),toe(inv(nr^2),inv(ng^2))
    F = cholesky(Symmetric(E))
    L,U = Matrix(F.L),Matrix(F.U)
    K = Diagonal(n1*sin(theta) .- collect(-N:N)*(wave/p))
    H = U*(K*P*K-I)*L
    modes = eigen(Symmetric(H),1:k)
    rows = (N+1-nc):(N+1+nc)
    W0 = modes.vectors[rows,:]
    W = LowerTriangular(L[1:k,1:k])*W0
    q = sqrt.(complex.(modes.values))
    V = (UpperTriangular(U[1:k,1:k])\W0)*Diagonal(q)
    X = Diagonal(exp.(-2pi/wave*d .* q))
    kx = diag(K)[rows]
    outgoing(x) = x >= 0 ? complex(sqrt(x)) : -sqrt(complex(x))
    y1 = outgoing.(n1^2 .- kx.^2)./n1^2
    y2 = outgoing.(n2^2 .- kx.^2)./n2^2
    a,b = im*Diagonal(y1)*W, im*Diagonal(y2)*W
    system = [a+V (a-V)*X; (b-V)*X b+V]
    rhs = zeros(ComplexF64,2k)
    rhs[nc+1] = im*(cos(theta)/n1+y1[nc+1])
    solution = system\rhs
    incident = zeros(ComplexF64,k); incident[nc+1] = 1
    vt = [W*X W]*solution
    vr = [W W*X]*solution-incident
    return abs2.(vr).*real.(y1.*(n1/cos(theta))),
           abs2.(vt).*real.(y2.*(n1/cos(theta)))
end

@testset "CPU single-layer solver" begin
    for T in (Float32,Float64), IT in (Int32,Int)
        for sample in ((.37,.21,1.65,1.1,.11),
                       (.5,.21,1.2,1.2,0.),
                       (.37,0.,1.65,1.1,.11))
            f,d,nr,ng,theta = T.(sample)
            args = (T(1),f,d,nr,ng,T(1),T(1.2),T(.71),theta,IT(4))
            tol = T === Float32 ? 8e-5 : 2e-10
            for (fn,ref) in ((rcwa_TE,reference_rcwa(false,args)),
                             (rcwa_TM,tm_reference(args;Nc=args[end],factorization=:direct_p)))
                r,t = fn(args...)
                @test r ≈ ref[1] rtol=5e-4 atol=tol
                @test t ≈ ref[2] rtol=5e-4 atol=tol
            end
            for nc in (IT(2),IT(4))
                r,t = fast_rcwa_TE(args...,nc)
                rr,tt = reference_rcwa(false,args;Nc=nc)
                @test r ≈ rr rtol=5e-4 atol=tol
                @test t ≈ tt rtol=5e-4 atol=tol
                r,t = fast_rcwa_TM(args...,nc)
                rr,tt = historical_fast_tm_reference(args,nc)
                @test r ≈ rr rtol=5e-4 atol=tol
                @test t ≈ tt rtol=5e-4 atol=tol
                if nc == args[end]
                    rr,tt = tm_reference(args;Nc=nc,factorization=:direct_p)
                    @test r ≈ rr rtol=5e-4 atol=tol
                    @test t ≈ tt rtol=5e-4 atol=tol
                end
            end
        end
    end
end

@testset "CPU modes and correlation" begin
    for T in (Float32,Float64), IT in (Int32,Int)
        p,f,nr,ng,n1,n2,wave,theta = T.((1,.37,1.65,1.1,1,1.2,.71,.11))
        q,W = modes_TE(p,f,nr,ng,n1,n2,wave,theta,IT(-3),IT(3))
        @test all(isfinite,q) && all(isfinite,W)
        @test all(x -> isapprox(norm(x),1;atol=2e-5),eachcol(W))
        q,W = modes_TM(p,f,nr,ng,n1,n2,wave,theta,IT(-3),IT(3))
        E = [i==j ? nr^2*f+ng^2*(1-f) :
             (nr^2-ng^2)*f*sinc(f*(i-j)) for i in 1:7,j in 1:7]
        K = Diagonal(n1*sin(theta) .- collect(-3:3)*(wave/p))
        A = E*(K*(E\K)-I)
        @test all(isfinite,q) && all(isfinite,W)
        @test norm(A*W+W*Diagonal(q.^2))/max(norm(A*W),1) < 3e-4
        x = Complex{T}.(1:7) .+ im .* Complex{T}.(7:-1:1)
        y = reverse(x)
        expected = [sum((x[i]*conj(y[i-k]) for i in 1:7 if 1 <= i-k <= 7);
                        init=zero(eltype(x))) for k in -3:3]
        @test xcorr_centered(x,y,IT(-3),IT(3)) ≈ expected rtol=2e-6
        for (lo,hi) in ((-3,3),(-2,3),(1,4),(0,0))
            _,V = modes_TM(p,f,nr,ng,n1,n2,wave,theta,IT(lo),IT(hi))
            P = [i==j ? f/nr^2+(1-f)/ng^2 :
                 (inv(nr^2)-inv(ng^2))*f*sinc(f*(i-j)) for i in lo:hi,j in lo:hi]
            @test all(v -> isapprox(dot(v,P*v),1;atol=2e-5), eachcol(V))
        end
    end
end

@testset "CPU order bounds and zeroth order" begin
    for T in (Float32,Float64)
        args = T.((1,.37,.21,1.65,1.1,1,1.2,.71,.11))
        for (full,fast) in ((rcwa_TE,fast_rcwa_TE),(rcwa_TM,fast_rcwa_TM))
            r,t = full(args...,0)
            @test r isa Vector{Float64} && t isa Vector{Float64}
            @test sum(r)+sum(t) ≈ 1 atol=2e-5
            @test_throws ArgumentError full(args...,-1)
            @test_throws ArgumentError fast(args...,4,5)
            @test_throws ArgumentError fast(args...,4,-1)
        end
    end
end
