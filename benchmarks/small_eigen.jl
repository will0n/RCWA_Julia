using CUDA, LinearAlgebra, MKL, Statistics, Random, Printf, TOML
if !isdefined(@__MODULE__,:fast_rcwa_TE)
    include(joinpath(@__DIR__,"..","rcwa_CUDA.jl"))
end
if !isdefined(@__MODULE__, :SmallTEEigen)
    include(joinpath(@__DIR__,"..","experimental","small_eigen.jl"))
end
using .SmallTEEigen
CUDA.allowscalar(false)
BLAS.set_num_threads(4)

function te_input(N=40; f=.37f0, nr=1.65f0, ng=1.1f0, theta=.11f0, wavelength=.71f0)
    coeff = [nr^2*f+ng^2*(1-f); [(nr^2-ng^2)*sinc(f*i)*f for i=1:2N]]
    E = cuda_toeplitz(coeff,coeff)
    orders = CuArray(collect(Int32(-N):Int32(N)))
    kx = @. sin(theta)-orders*wavelength
    A = Diagonal(kx.^2)-E
    return A,Array(A)
end

# Low-level cuSOLVER Jacobi baseline with persistent parameter/work buffers.
function library_workspace(A)
    S = CUDA.CUSOLVER
    n = size(A,1)
    B,W,info = similar(A),CUDA.zeros(Float32,n),CUDA.zeros(Int32,1)
    params = Ref{S.syevjInfo_t}(C_NULL)
    S.cusolverDnCreateSyevjInfo(params)
    # Global relative tolerance kept below Float32 epsilon; explicit low-mode
    # accuracy is measured separately, as the high-order diagonal is large.
    S.cusolverDnXsyevjSetTolerance(params[],1e-8)
    S.cusolverDnXsyevjSetMaxSweeps(params[],100)
    count = Ref{Cint}(0)
    S.cusolverDnSsyevj_bufferSize(S.dense_handle(),'V','U',n,B,n,W,count,params[])
    work = CUDA.zeros(Float32,Int(count[]))
    return (;B,W,info,params=params[],work,n)
end

function library_jacobi!(ws,A)
    S = CUDA.CUSOLVER
    copyto!(ws.B,A)
    S.cusolverDnSsyevj(S.dense_handle(),'V','U',ws.n,ws.B,ws.n,ws.W,
        ws.work,length(ws.work),ws.info,ws.params)
    return ws.W,ws.B
end

function full_vectors(A;k=size(A,1))
    n = size(A,1)
    V = zeros(Float64,n,k)
    values = zeros(Float64,k)
    sweeps = 0
    for firstrow in 1:19:n
        rows = firstrow:min(firstrow+18,n)
        ws = JacobiWorkspace(n,k,rows)
        jacobi!(ws,A)
        sweeps = max(sweeps,check_convergence(ws))
        values .= Array(ws.values)
        V[rows,:] .= Array(ws.vectors)
    end
    return values,V,sweeps
end

function accuracy(A,C;k=19)
    l,V,sweeps = full_vectors(A;k=k)
    D = Float64.(C)
    ref = eigen(Symmetric(D),1:k)
    residual = maximum(norm(D*V[:,i]-l[i]*V[:,i]) for i=1:k)
    orth = norm(V'*V-I)
    delta = maximum(abs.(l-ref.values))
    println("accuracy delta=",delta," residual=",residual," orth=",orth," sweeps=",sweeps)
    @assert delta < 1e-4
    @assert residual < 2e-4
    @assert orth < 2e-4
    return delta,residual,orth,sweeps
end

function timed_jobs(jobs; samples=31, repeats=1)
    rng = MersenneTwister(678)
    data = [Float64[] for _ in jobs]
    for (_,fn,gpu) in jobs, _ in 1:5
        fn(); gpu && CUDA.synchronize()
    end
    for _ in 1:samples
        for j in randperm(rng,length(jobs))
            _,fn,gpu = jobs[j]
            GC.gc(false)
            CUDA.synchronize()
            start = time_ns()
            for _ in 1:repeats
                fn()
                gpu && CUDA.synchronize()
            end
            push!(data[j],(time_ns()-start)/1e3/repeats)
        end
    end
    for (j,(name,_,_)) in enumerate(jobs)
        @printf("%s: %.3f us [%.3f, %.3f]\n",name,median(data[j]),
            quantile(data[j],.1),quantile(data[j],.9))
    end
    flush(stdout)
    return data
end

function main()
    confirm = "--confirm" in ARGS
    smoke = "--smoke" in ARGS
    out = joinpath(@__DIR__,confirm ? "results_small_eigen_confirm" :
        smoke ? "results_small_eigen_smoke" : "results_small_eigen")
    mkpath(out)
    open(joinpath(out,"environment.toml"),"w") do io
        TOML.print(io,Dict("julia"=>string(VERSION),"cuda"=>string(pkgversion(CUDA)),
            "gpu"=>CUDA.name(CUDA.device()),"blas"=>string(BLAS.get_config()),
            "threads"=>BLAS.get_num_threads(),"N"=>40,"samples"=>smoke ? 7 : 31,
            "repeats"=>confirm ? 10 : 1,"warmups"=>5,"unit"=>"microseconds",
            "timing"=>"Randomized interleaved wall time; synchronize each GPU call; exclude pre-call GC/sync and matrix assembly. All eigenvectors required. CPU inplace reuses input buffer; custom reuse returns GPU status without host check; custom checked includes allocation and host convergence check. No clock locking."))
    end
    raw = open(joinpath(out,"samples.csv"),"w")
    summary = open(joinpath(out,"summary.csv"),"w")
    checks = open(joinpath(out,"accuracy.csv"),"w")
    println(raw,"kind,Nc,method,sample,us")
    println(summary,"kind,Nc,method,median_us,p10_us,p90_us")
    println(checks,"Nc,custom_value_error,custom_first19_absolute_residual,custom_first19_orthogonality,custom_sweeps,library_value_error,library_info")
    function record(kind,Nc,jobs)
        data = timed_jobs(jobs;samples=smoke ? 7 : 31,repeats=confirm ? 10 : 1)
        for (j,(name,_,_)) in enumerate(jobs)
            d = data[j]
            println(summary,"$kind,$Nc,$name,$(median(d)),$(quantile(d,.1)),$(quantile(d,.9))")
            for (i,t) in enumerate(d)
                println(raw,"$kind,$Nc,$name,$i,$t")
            end
        end
        flush(raw);flush(summary)
    end
    try
    A,C = te_input()
    delta,residual,orth,sweeps = accuracy(A,C)
    for Nc in (smoke || confirm ? (1,5,9) : (0:9))
        k,rows = 2Nc+1,(41-Nc):(41+Nc)
        ws = JacobiWorkspace(81,k,rows)
        lib = library_workspace(A)
        B = copy(C)
        cpu_inplace() = (copyto!(B,C);eigen!(Symmetric(B),1:k))
        cpu_roundtrip() = begin
            F = eigen(Symmetric(Array(A)),1:k)
            (CuArray(F.values),CuArray(F.vectors[rows,:]))
        end
        lib_select() = begin
            l,v = library_jacobi!(lib,A)
            (l[1:k],v[rows,1:k])
        end
        gpu_dc() = begin
            F = eigen(Symmetric(A))
            (F.values[1:k],F.vectors[rows,1:k])
        end
        try
            println("Nc=",Nc)
            jobs = [("cpu_partial",()->eigen(Symmetric(C),1:k),false),
                ("cpu_inplace",cpu_inplace,false),
                ("cpu_roundtrip",cpu_roundtrip,true),
                ("gpu_dc",gpu_dc,true),
                ("library_jacobi_reuse",lib_select,true),
                ("custom_reuse",()->jacobi!(ws,A),true),
                ("custom_checked_allocating",()->jacobi(A,k,rows),true)]
            record("eigen",Nc,jobs)
            println("custom info=",Array(ws.info)," library info=",Array(lib.info))
            library_error = maximum(abs.(Float64.(Array(lib.W)[1:k])-eigvals(Symmetric(Float64.(C)),1:k)))
            custom_error = maximum(abs.(Float64.(Array(ws.values))-eigvals(Symmetric(Float64.(C)),1:k)))
            println("library low eigenvalue error=",library_error)
            check_convergence(ws)
            @assert Array(lib.info)[1] == 0
            println(checks,"$Nc,$custom_error,$residual,$orth,$sweeps,$library_error,$(Array(lib.info)[1])")
            flush(checks)
        finally
            CUDA.CUSOLVER.cusolverDnDestroySyevjInfo(lib.params)
        end
        args = (1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,.71f0,.11f0,Int32(40),Int32(Nc))
        record("rcwa",Nc,[("cpu_default",()->fast_rcwa_TE(args...),true),
            ("custom_checked",()->fast_rcwa_TE(args...;eigensolver=jacobi),true)])
    end
    finally
        close(raw);close(summary);close(checks)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
