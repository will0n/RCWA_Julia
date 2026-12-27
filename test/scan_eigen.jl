# Standalone scan correctness suite. Run separately from performance timings:
# julia --threads=16 test/scan_eigen.jl
# Dependency guards let this file also run in an already loaded test session.
using Test, LinearAlgebra, CUDA, MKL

if !isdefined(@__MODULE__, :reference_rcwa)
    include(joinpath(@__DIR__, "cuda_reference_suite.jl"))
end
if !isdefined(@__MODULE__, :SmallTEEigen)
    include(joinpath(@__DIR__, "..", "experimental", "small_eigen.jl"))
end
if !isdefined(@__MODULE__, :PartialTEEigen)
    include(joinpath(@__DIR__, "..", "experimental", "partial_eigen.jl"))
end
if !isdefined(@__MODULE__, :CPUScan)
    include(joinpath(@__DIR__, "..", "experimental", "cpu_scan.jl"))
end
using .SmallTEEigen, .PartialTEEigen, .CPUScan
if !isdefined(@__MODULE__, :fast_rcwa_TE_scan)
    include(joinpath(@__DIR__, "..", "experimental", "te_scan.jl"))
end
CUDA.functional() || error("A functional CUDA device is required")
CUDA.allowscalar(false)

# Independent CPU construction; deliberately does not import/redefine the
# benchmark's scan_inputs helper or trigger its module includes.
function scan_test_inputs(wavelengths; angles=fill(.11f0,length(wavelengths)),
                          N=40, f=.37f0, nr=1.65f0, ng=1.1f0)
    wave, theta = Float32.(collect(wavelengths)), Float32.(collect(angles))
    length(wave) == length(theta) || throw(DimensionMismatch("scan lengths differ"))
    n = 2N+1
    coefficients = Float32[nr^2*f+ng^2*(1-f);
        [(nr^2-ng^2)*sinc(f*j)*f for j in 1:2N]]
    C = Array{Float32,3}(undef,n,n,length(wave))
    for point in eachindex(wave), col in 1:n, row in 1:n
        kx = sin(theta[point])-Float32(row-N-1)*wave[point]
        C[row,col,point] = (row == col ? kx*kx : 0f0)-coefficients[abs(row-col)+1]
    end
    return C, wave, theta
end

function scan_test_eigenpairs(C, values, vectors)
    L, V = Float64.(Array(values)), Float64.(Array(vectors))
    k, batch = size(L)
    @test size(V) == (size(C,1),k,batch)
    for point in 1:batch
        D, W, lambda = Float64.(C[:,:,point]), V[:,:,point], L[:,point]
        @test all(isfinite, lambda) && all(isfinite, W)
        @test issorted(lambda)
        @test maximum(abs.(lambda-eigvals(Symmetric(D),1:k))) < 1e-4
        @test maximum(norm(D*W[:,j]-lambda[j]*W[:,j]) for j in 1:k) < 2e-4
        @test norm(W'W-I) < 2e-4
    end
end

function scan_test_jacobi_full(A, k)
    n, _, batch = size(A)
    vectors = zeros(Float32,n,k,batch)
    values = zeros(Float32,k,batch)
    # The complete n=81 eigenvectors do not fit the shared-memory budget.
    # Each row chunk follows the identical rotation sequence for the same A.
    for firstrow in 1:19:n
        rows = firstrow:min(n,firstrow+18)
        ws = BatchJacobiWorkspace(n,k,rows,batch)
        jacobi_batch!(ws,A)
        @test all(>(0),check_batch_convergence(ws))
        chunkvalues = Array(ws.values)
        if firstrow == 1
            copyto!(values,chunkvalues)
        else
            @test chunkvalues == values
        end
        vectors[rows,:,:] .= Array(ws.vectors)
    end
    return values,vectors
end

@testset "Batched Jacobi independent points and full eigenpairs" begin
    for batch in (1,2,7,65)
        wavelengths = batch == 1 ? Float32[.71] : collect(range(.68f0,.74f0;length=batch))
        C,_,_ = scan_test_inputs(wavelengths)
        original, A = copy(C), CuArray(C)
        for Nc in (1,5,9)
            k,rows = 2Nc+1,(41-Nc):(41+Nc)
            ws = BatchJacobiWorkspace(81,k,rows,batch)
            jacobi_batch!(ws,A)
            @test length(check_batch_convergence(ws)) == batch
            L,V = Array(ws.values),Array(ws.vectors)
            @test size(L) == (k,batch)
            @test size(V) == (k,k,batch)
            # Exact agreement detects point-offset and output-overlap errors;
            # each point has a different matrix except the batch=1 boundary.
            for point in 1:batch
                single = JacobiWorkspace(81,k,rows;compact=true)
                jacobi!(single,CuArray(C[:,:,point]))
                check_convergence(single)
                @test L[:,point] == Array(single.values)
                @test V[:,:,point] == Array(single.vectors)
            end
            if batch == 7
                fullL,fullV = scan_test_jacobi_full(A,k)
                scan_test_eigenpairs(C,fullL,fullV)
                @test fullL == L
                @test fullV[rows,:,:] == V
            end
        end
        @test C == original
        @test Array(A) == original
    end
    C,_,_ = scan_test_inputs([.71f0,.72f0,.73f0];N=4)
    A = CuArray(C)
    L,V = scan_test_jacobi_full(A,9)
    scan_test_eigenpairs(C,L,V)
    scalar = reshape(Float32[3,-2,5],1,1,3)
    l,v = jacobi_batch(CuArray(scalar),1,1:1)
    @test Array(l) == reshape(Float32[3,-2,5],1,3)
    @test Array(v) == ones(Float32,1,1,3)
end

@testset "Batched status isolation and reuse" begin
    C,_,_ = scan_test_inputs([.68f0,.70f0,.72f0,.74f0,.76f0])
    ws = BatchJacobiWorkspace(81,3,40:42,5)
    A = CuArray(C)
    jacobi_batch!(ws,A)
    check_batch_convergence(ws)
    expectedL,expectedV = Array(ws.values),Array(ws.vectors)
    invalid = copy(C)
    invalid[1,1,3] = NaN32
    jacobi_batch!(ws,CuArray(invalid);max_sweeps=8)
    info = Array(ws.info)
    @test findall(!=(0),info[1,:]) == [3]
    @test_throws ErrorException check_batch_convergence(ws)
    @test Array(ws.values)[:,[1,2,4,5]] == expectedL[:,[1,2,4,5]]
    @test Array(ws.vectors)[:,:,[1,2,4,5]] == expectedV[:,:,[1,2,4,5]]
    offdiag = copy(C)
    offdiag[1,2,3] = offdiag[2,1,3] = NaN32
    jacobi_batch!(ws,CuArray(offdiag))
    @test findall(!=(0),Array(ws.info)[1,:]) == [3]
    @test_throws ErrorException check_batch_convergence(ws)
    small_invalid = reshape(Float32[1,NaN,NaN,2],2,2,1)
    @test_throws ErrorException jacobi_batch(CuArray(small_invalid),2,1:2)
    jacobi_batch!(ws,A)
    @test all(>(0),check_batch_convergence(ws))
    @test Array(ws.values) == expectedL
    @test Array(ws.vectors) == expectedV
    jacobi_batch!(ws,A;max_sweeps=1)
    @test any(!=(0),Array(ws.info)[1,:])
    @test_throws ErrorException check_batch_convergence(ws)
    @test_throws ArgumentError BatchJacobiWorkspace(81,3,40:42,0)
    @test_throws ArgumentError jacobi_batch!(ws,A;tol=NaN32)
    @test_throws ArgumentError jacobi_batch!(ws,A;max_sweeps=0)
    @test_throws DimensionMismatch jacobi_batch!(ws,CUDA.zeros(Float32,81,81,4))
end

@testset "Davidson parameter continuation and lowest spectrum" begin
    cases = [
        ("wavelength",collect(range(.68f0,.74f0;length=7)),fill(.11f0,7),1.65f0,1.1f0),
        ("wavelength_reverse",collect(range(.74f0,.68f0;length=7)),fill(.11f0,7),1.65f0,1.1f0),
        ("angle",fill(.71f0,7),collect(range(.08f0,.14f0;length=7)),1.65f0,1.1f0),
        ("angle_reverse",fill(.71f0,7),collect(range(.14f0,.08f0;length=7)),1.65f0,1.1f0),
        ("parameter_jump",Float32[.68,.681,.682,1.1,.72,.719,.718],fill(.11f0,7),1.65f0,1.1f0),
        ("uniform_crossing",fill(.71f0,7),collect(range(-.03f0,.03f0;length=7)),1.2f0,1.2f0),
        ("cutoff",collect(range(1.1946926f0*.9998f0,1.1946926f0*1.0002f0;length=7)),fill(.11f0,7),1.65f0,1.1f0),
        ("high_contrast",fill(.71f0,7),collect(range(.5f0,.7f0;length=7)),3.5f0,1f0),
    ]
    for (name,wave,theta,nr,ng) in cases, k in (3,11)
        @testset "$name k=$k" begin
            C,wavelengths,angles = scan_test_inputs(wave;angles=theta,nr=nr,ng=ng)
            A = CuArray(C)
            ws = DavidsonScanWorkspace(81,k,7)
            for warm in (false,true)
                davidson_scan!(ws,A;warm=warm,restart_interval=3)
                info = Array(ws.info)
                @test all(==(0),info[1,:])
                if any(!=(0),info[1,:])
                    @test_throws ErrorException check_davidson_scan(ws)
                    continue
                end
                @test check_davidson_scan(ws) == info
                @test info[3,:] == (warm ? Int32[0,1,1,0,1,1,0] : zeros(Int32,7))
                @test all(i -> 1 <= i <= 40,info[2,:])
                @test maximum(Array(ws.residuals)) <= 2f-5
                scan_test_eigenpairs(C,ws.values,ws.vectors)
                L,V = Array(ws.values),Array(ws.vectors)
                # Repeat each scan from an independent cold first point.
                davidson_scan!(ws,A;warm=warm,restart_interval=3)
                @test check_davidson_scan(ws) == info
                @test Array(ws.values) == L
                @test Array(ws.vectors) == V
                if warm
                    Nc = (k-1)÷2
                    rows = (41-Nc):(41+Nc)
                    # Evaluate outputs, not eigenvector signs or individual
                    # columns in a (near-)degenerate invariant subspace.
                    for point in 1:7
                        args = (1f0,.37f0,.21f0,nr,ng,1f0,1.2f0,
                            wavelengths[point],angles[point],Int32(40))
                        selected = V[rows,:,point]
                        solver = (input,count,requested_rows) -> (L[:,point],selected)
                        r,t = fast_rcwa_TE(args...,Int32(Nc);eigensolver=solver)
                        rref,tref = reference_rcwa(false,args;Nc=Nc)
                        @test Array(r) ≈ rref atol=2e-5 rtol=5e-4
                        @test Array(t) ≈ tref atol=2e-5 rtol=5e-4
                    end
                end
            end
            @test Array(A) == C
        end
    end
end

@testset "GPU scan assembly and complete RCWA scan" begin
    cases = (
        ("paired",1f0,.37f0,1.65f0,1.1f0,1f0,Float32[.68,.71,.74],Float32[.08,.11,.14]),
        ("nonunit_scale",1.3f0,.43f0,1.65f0,1.1f0,1.25f0,Float32[.8,.82,.84],Float32[-.05,0,.05]),
        ("cutoff",1f0,.37f0,1.65f0,1.1f0,1f0,
            1.1946926f0.*Float32[.9998,.9999,1.0001],fill(.11f0,3)),
    )
    for (name,p,f,nr,ng,n1,wavelengths,angles) in cases
        @testset "$name" begin
            A = te_scan_matrices(p,f,nr,ng,n1,wavelengths,angles,40)
            original = Array(A)
            @test size(original) == (81,81,3)
            # Independent Float64 matrix formula, including non-unit p/n1.
            p64,f64,nr64,ng64,n164 = Float64.((p,f,nr,ng,n1))
            coeff = [nr64^2*f64+ng64^2*(1-f64);
                [(nr64^2-ng64^2)*sinc(f64*j)*f64 for j in 1:80]]
            E = [coeff[abs(i-j)+1] for i in 1:81,j in 1:81]
            for point in 1:3
                kx = n164*sin(Float64(angles[point])) .-
                    collect(-40:40)*(Float64(wavelengths[point])/p64)
                expected = Matrix(Diagonal(kx.^2))-E
                @test original[:,:,point] ≈ expected atol=3e-5 rtol=3e-6
                @test original[:,:,point] == original[:,:,point]'
                # Preserve the existing single-point Float32 assembly exactly,
                # including its separate square and subtraction rounding.
                coefficients = [nr^2*f+ng^2*(1-f);[(nr^2-ng^2)*sinc(f*j)*f for j in 1:80]]
                E_gpu = cuda_toeplitz(coefficients,coefficients)
                orders_gpu = CuArray(collect(Int32(-40):Int32(40)))
                kx0,step = n1*sin(angles[point]),wavelengths[point]/p
                kx_gpu = @. kx0-orders_gpu*step
                single_A = Diagonal(kx_gpu.^2)-E_gpu
                @test original[:,:,point] == Array(single_A)
            end
            for Nc in (1,5,9)
                backends = Nc <= 5 ? (:cpu,:jacobi,:davidson_cold,:davidson_warm) : (:cpu,:jacobi)
                for backend in backends
                    @testset "Nc=$Nc backend=$backend" begin
                        r,t = fast_rcwa_TE_scan(p,f,.21f0,nr,ng,n1,1.2f0,
                            wavelengths,angles,40,Nc;backend=backend,workers=1,restart_interval=2)
                        R,T = Array(r),Array(t)
                        @test size(R) == size(T) == (2Nc+1,3)
                        @test all(isfinite,R) && all(isfinite,T)
                        for point in 1:3
                            args = (p,f,.21f0,nr,ng,n1,1.2f0,wavelengths[point],angles[point],Int32(40))
                            rref,tref = reference_rcwa(false,args;Nc=Nc)
                            @test R[:,point] ≈ rref atol=2e-5 rtol=5e-4
                            @test T[:,point] ≈ tref atol=2e-5 rtol=5e-4
                        end
                    end
                end
            end
            @test Array(A) == original
        end
    end
    wave,theta = Float32[.71,.72],Float32[.11,.12]
    A = te_scan_matrices(1f0,.37f0,1.65f0,1.1f0,1f0,wave,theta,40)
    @test_throws ArgumentError te_scan_modes(A,1;backend=:unknown)
    @test_throws ArgumentError te_scan_modes(A,-1)
    @test_throws ArgumentError te_scan_modes(A,9;backend=:davidson_warm)
    @test_throws DimensionMismatch te_scan_matrices(1f0,.37f0,1.65f0,1.1f0,1f0,wave,Float32[.11],40)
    @test_throws ArgumentError te_scan_matrices(1f0,.37f0,1.65f0,1.1f0,1f0,wave,theta,-1)
    @test_throws ArgumentError fast_rcwa_TE_scan(1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,
        wave,theta,40,41)
end

@testset "Davidson bad seeds, failure recovery, and reset" begin
    C,_,_ = scan_test_inputs([.71f0,.72f0,.73f0,.74f0,.75f0])
    A = CuArray(C)
    for k in (3,11)
        ws = DavidsonWorkspace(81,k)
        F = eigen(Symmetric(Float64.(C[:,:,1])))
        # Exact high-mode eigenvectors have tiny residuals but are the wrong
        # target spectrum. Fresh exploration must prevent false convergence.
        copyto!(ws.seed,Float32.(F.vectors[:,end-k-1:end]))
        fill!(ws.seed_valid,Int32(1))
        davidson!(ws,CuArray(C[:,:,1]);warm_start=true)
        @test Array(ws.info)[1] == 0
        if Array(ws.info)[1] == 0
            check_davidson(ws)
            @test Array(ws.info)[3] == 1
            scan_test_eigenpairs(C[:,:,1:1],reshape(Array(ws.values),k,1),
                reshape(Array(ws.vectors),81,k,1))
        end
        davidson!(ws,CuArray(C[:,:,1]);maxiter=1)
        @test_throws ErrorException check_davidson(ws)
        @test Array(ws.seed_valid) == Int32[0]
        davidson!(ws,CuArray(C[:,:,1]);warm_start=true)
        @test check_davidson(ws) >= 1
        @test Array(ws.info)[3] == 0
        reset_davidson!(ws)
        @test Array(ws.seed_valid) == Int32[0]
    end
    scan = DavidsonScanWorkspace(81,3,5)
    invalid = copy(C)
    invalid[1,1,3] = NaN32
    davidson_scan!(scan,CuArray(invalid);restart_interval=16)
    info = Array(scan.info)
    @test findall(!=(0),info[1,:]) == [3]
    @test_throws ErrorException check_davidson_scan(scan)
    @test info[3,:] == Int32[0,1,1,0,1]
    davidson_scan!(scan,A;restart_interval=1)
    @test all(==(0),check_davidson_scan(scan)[3,:])
    scan_test_eigenpairs(C,scan.values,scan.vectors)
    davidson_scan!(scan,A;restart_interval=16)
    @test check_davidson_scan(scan)[3,:] == Int32[0,1,1,1,1]
    scan_test_eigenpairs(C,scan.values,scan.vectors)
    @test_throws ArgumentError DavidsonScanWorkspace(81,3,0)
    @test_throws ArgumentError davidson_scan!(scan,A;restart_interval=0)
    @test_throws ArgumentError davidson_scan!(scan,A;maxiter=0)
    @test_throws ArgumentError davidson_scan!(scan,A;tol=0)
    @test_throws DimensionMismatch davidson_scan!(scan,CUDA.zeros(Float32,81,81,4))
end

@testset "CPU scan worker consistency and buffer contracts" begin
    saved_threads = BLAS.get_num_threads()
    try
        BLAS.set_num_threads(1)
        C,_,_ = scan_test_inputs(range(.68f0,.74f0;length=17))
        original = copy(C)
        values,vectors = cpu_scan(C,3,1:81;workers=1)
        scan_test_eigenpairs(C,values,vectors)
        for workers in filter(w -> w <= Threads.nthreads(),(1,8,16))
            L,V = cpu_scan(C,3,40:42;workers=workers)
            @test L == values
            @test V == vectors[40:42,:,:]
            outputL,outputV = similar(L),similar(V)
            returned = cpu_scan!(outputL,outputV,C,3,40:42;workers=workers)
            @test returned[1] === outputL && returned[2] === outputV
            @test outputL == L && outputV == V
            @test C == original
            @test BLAS.get_num_threads() == 1
        end
        @test_throws ArgumentError cpu_scan(C,0,1:81)
        @test_throws ArgumentError cpu_scan(C,3,4:3)
        @test_throws ArgumentError cpu_scan(C,3,1:82)
        @test_throws ArgumentError cpu_scan(C,3,1:81;workers=0)
        @test_throws ArgumentError cpu_scan(C,3,1:81;workers=Threads.nthreads()+1)
        @test_throws DimensionMismatch cpu_scan(zeros(Float32,7,6,1),3,1:7)
        @test_throws ArgumentError cpu_scan(zeros(Float32,7,7,0),3,1:7)
        @test_throws DimensionMismatch cpu_scan!(zeros(Float32,2,17),zeros(Float32,81,3,17),C,3,1:81)
        @test_throws ArgumentError cpu_scan!(zeros(Float32,81,17),C,C,81,1:81)
    finally
        BLAS.set_num_threads(saved_threads)
    end
end
