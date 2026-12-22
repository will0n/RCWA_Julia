include(joinpath(@__DIR__,"small_eigen.jl"))
include(joinpath(@__DIR__,"..","experimental","partial_eigen.jl"))
using .PartialTEEigen
using SHA

function jacobi_allrows(A,k;compact=false)
    n = size(A,1)
    V = zeros(Float64,n,k)
    lambda = zeros(Float64,k)
    iterations = 0
    for firstrow in 1:19:n
        rows = firstrow:min(n,firstrow+18)
        ws = JacobiWorkspace(n,k,rows;compact=compact)
        jacobi!(ws,A)
        iterations = max(iterations,check_convergence(ws))
        V[rows,:] .= Array(ws.vectors)
        lambda .= Array(ws.values)
    end
    return lambda,V,iterations
end

function partial_main()
    confirm = "--confirm" in ARGS
    samples,repeats = 31,confirm ? 10 : 5
    orders = confirm ? (1,3,5,9) : (0:9)
    out = joinpath(@__DIR__,confirm ? "results_partial_eigen_confirm" : "results_partial_eigen")
    mkpath(out)
    open(joinpath(out,"environment.toml"),"w") do io
        TOML.print(io,Dict("julia"=>string(VERSION),"cuda"=>string(pkgversion(CUDA)),
            "gpu"=>CUDA.name(CUDA.device()),"blas"=>string(BLAS.get_config()),
            "threads"=>BLAS.get_num_threads(),"samples"=>samples,"repeats"=>repeats,
            "N"=>40,"Nc"=>collect(orders),"warmups"=>5,"unit"=>"microseconds",
            "davidson_k_limit"=>11,"davidson_residual_tolerance"=>2e-5,
            "davidson_maxiter"=>40,"precision_gate"=>"value error <1e-4, full absolute eigenpair residual <2e-4, orthogonality <2e-4",
            "timing"=>"Randomized interleaved synchronized wall time. Every GPU call is synchronized, including within repeats. Assembly, pre-call GC and synchronization excluded. Reuse jobs omit host status checking; checked jobs include allocation, cropping and status checking. No clock locking. All starts are cold eigensolver starts, not warmed eigenvectors.",
            "parameters"=>"p=1, f=.37, nr=1.65, ng=1.1, n1=1, n2=1.2, d=.21, wavelength=.71, theta=.11",
            "jacobi_sha256"=>bytes2hex(sha256(read(joinpath(@__DIR__,"..","experimental","small_eigen.jl")))),
            "davidson_sha256"=>bytes2hex(sha256(read(joinpath(@__DIR__,"..","experimental","davidson.jl"))))))
    end
    raw = open(joinpath(out,"samples.csv"),"w")
    summary = open(joinpath(out,"summary.csv"),"w")
    checks = open(joinpath(out,"accuracy.csv"),"w")
    println(raw,"kind,Nc,method,sample,us")
    println(summary,"kind,Nc,method,median_us,p10_us,p90_us")
    println(checks,"Nc,method,value_error,absolute_residual,orthogonality,iterations,qualified")
    function record(kind,Nc,jobs)
        data = timed_jobs(jobs;samples=samples,repeats=repeats)
        for (j,(name,_,_)) in enumerate(jobs)
            d = data[j]
            println(summary,"$kind,$Nc,$name,$(median(d)),$(quantile(d,.1)),$(quantile(d,.9))")
            for (i,t) in enumerate(d)
                println(raw,"$kind,$Nc,$name,$i,$t")
            end
        end
        flush(raw);flush(summary)
    end
    function verify(Nc,name,D,l,V,iterations)
        lambda,W = Float64.(Array(l)),Float64.(Array(V))
        k = length(lambda)
        error = maximum(abs.(lambda-eigvals(Symmetric(D),1:k)))
        residual = maximum(norm(D*W[:,i]-lambda[i]*W[:,i]) for i in 1:k)
        orth = norm(W'W-I)
        qualified = error < 1e-4 && residual < 2e-4 && orth < 2e-4
        println(checks,"$Nc,$name,$error,$residual,$orth,$iterations,$qualified")
        println("accuracy Nc=$Nc $name value=$error residual=$residual orth=$orth qualified=$qualified")
        flush(checks)
        return qualified
    end
    try
        A,C = te_input()
        D = Float64.(C)
        for Nc in orders
            k,rows = 2Nc+1,(41-Nc):(41+Nc)
            old = JacobiWorkspace(81,k,rows;compact=false)
            compact = JacobiWorkspace(81,k,rows;compact=true)
            sx = SyevdxWorkspace(81,k)
            l,v = syevdx!(sx,A)
            check_syevdx(sx)
            verify(Nc,"syevdx",D,l,v,0)
            cpu = eigen(Symmetric(C),1:k)
            verify(Nc,"cpu_mkl",D,cpu.values,cpu.vectors,0)
            lo,vo,it = jacobi_allrows(A,k)
            lc,vc,itc = jacobi_allrows(A,k;compact=true)
            @assert lo == lc && vo == vc
            @assert verify(Nc,"jacobi_old",D,lo,vo,it)
            @assert verify(Nc,"jacobi_compact",D,lc,vc,itc)
            B = copy(C)
            cpu_rt() = begin
                F = eigen(Symmetric(Array(A)),1:k)
                (CuArray(F.values),CuArray(F.vectors[rows,:]))
            end
            sx_select() = begin
                syevdx!(sx,A)
                (sx.values[1:k],sx.matrix[rows,1:k])
            end
            jobs = [("cpu",()->eigen(Symmetric(C),1:k),false),
                ("cpu_inplace",()->(copyto!(B,C);eigen!(Symmetric(B),1:k)),false),
                ("cpu_roundtrip",cpu_rt,true),("syevdx_reuse",sx_select,true),
                ("syevdx_checked",()->syevdx(A,k,rows),true),
                ("jacobi_old_reuse",()->jacobi!(old,A),true),
                ("jacobi_compact_reuse",()->jacobi!(compact,A),true),
                ("jacobi_old_checked",()->jacobi(A,k,rows;compact=false),true),
                ("jacobi_compact_checked",()->jacobi(A,k,rows;compact=true),true)]
            dw = k <= 11 ? DavidsonWorkspace(81,k) : nothing
            if dw !== nothing
                ld,vd = davidson!(dw,A)
                iterations = check_davidson(dw)
                @assert verify(Nc,"davidson",D,ld,vd,iterations)
                select_davidson() = begin
                    l,v = davidson!(dw,A)
                    (l,v[rows,:])
                end
                push!(jobs,("davidson_reuse",select_davidson,true))
                push!(jobs,("davidson_checked",()->davidson(A,k,rows),true))
            end
            println("eigen Nc=$Nc")
            record("eigen",Nc,jobs)
            args = (1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,.71f0,.11f0,Int32(40),Int32(Nc))
            compact_fn(A,k,rows) = jacobi(A,k,rows;compact=true)
            rcwa_jobs = [("cpu_default",()->fast_rcwa_TE(args...),true),
                ("jacobi_old",()->fast_rcwa_TE(args...;eigensolver=jacobi),true),
                ("jacobi_compact",()->fast_rcwa_TE(args...;eigensolver=compact_fn),true)]
            if dw !== nothing
                push!(rcwa_jobs,("davidson",()->fast_rcwa_TE(args...;eigensolver=davidson),true))
            end
            record("rcwa",Nc,rcwa_jobs)
        end
    finally
        close(raw);close(summary);close(checks)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    partial_main()
end
