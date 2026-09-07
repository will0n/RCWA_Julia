include(joinpath(@__DIR__,"partial_eigen.jl"))
include(joinpath(@__DIR__,"..","experimental","cpu_scan.jl"))
using .CPUScan
include(joinpath(@__DIR__,"..","experimental","te_scan.jl"))

function scan_inputs(batch;kind=:wavelength,N=40,f=.37f0,nr=1.65f0,ng=1.1f0,
                     start=nothing,stop=nothing)
    batch >= 1 || throw(ArgumentError("batch must be positive"))
    wavelengths = fill(.71f0,batch)
    angles = fill(.11f0,batch)
    if kind == :wavelength
        wavelengths .= range(isnothing(start) ? .68f0 : Float32(start),
            isnothing(stop) ? .74f0 : Float32(stop);length=max(2,batch))[1:batch]
    elseif kind == :angle
        angles .= range(isnothing(start) ? .08f0 : Float32(start),
            isnothing(stop) ? .14f0 : Float32(stop);length=max(2,batch))[1:batch]
    else
        throw(ArgumentError("unknown scan kind"))
    end
    coeff = [nr^2*f+ng^2*(1-f);[(nr^2-ng^2)*sinc(f*i)*f for i in 1:2N]]
    n = 2N+1
    A = Array{Float32}(undef,n,n,batch)
    for point in 1:batch, j in 1:n, i in 1:n
        kx = sin(angles[point])-Float32(i-N-1)*wavelengths[point]
        A[i,j,point] = (i==j ? kx*kx : 0f0)-coeff[abs(i-j)+1]
    end
    return A,wavelengths,angles
end

function scan_smoke()
    C,_,_ = scan_inputs(16)
    A = CuArray(C)
    for Nc in (1,5,9)
        k,rows = 2Nc+1,(41-Nc):(41+Nc)
        ws = BatchJacobiWorkspace(81,k,rows,16)
        jacobi_batch!(ws,A)
        println("batch Nc=$Nc sweeps=$(check_batch_convergence(ws))")
        for point in 1:16
            l,v = jacobi(CuArray(C[:,:,point]),k,rows;compact=true)
            @assert Array(l) == Array(ws.values)[:,point]
            @assert Array(v) == Array(ws.vectors)[:,:,point]
        end
        if k <= 11
            dw = DavidsonScanWorkspace(81,k,16)
            for warm in (false,true)
                davidson_scan!(dw,A;warm=warm)
                info = Array(dw.info)
                println("Davidson Nc=$Nc warm=$warm info=$info")
                check_davidson_scan(dw)
                L,V = Array(dw.values),Array(dw.vectors)
                for point in 1:16
                    D = Float64.(C[:,:,point])
                    delta = maximum(abs.(L[:,point]-eigvals(Symmetric(D),1:k)))
                    @assert delta < 1e-4
                end
            end
        end
    end
end

function scan_timed_jobs(jobs;samples=21)
    rng = MersenneTwister(912)
    data = [Float64[] for _ in jobs]
    saved = BLAS.get_num_threads()
    try
        for (_,fn,threads) in jobs
            BLAS.set_num_threads(threads)
            for _ in 1:5
                fn(); CUDA.synchronize()
            end
        end
        for _ in 1:samples, j in randperm(rng,length(jobs))
            name,fn,threads = jobs[j]
            BLAS.set_num_threads(threads)
            GC.gc(false); CUDA.synchronize()
            start = time_ns()
            fn(); startswith(name,"cpu_reuse_") || CUDA.synchronize()
            push!(data[j],(time_ns()-start)/1e3)
        end
    finally
        BLAS.set_num_threads(saved)
    end
    for (j,(name,_,_)) in enumerate(jobs)
        @printf("%s: %.3f ms [%.3f, %.3f]\n",name,median(data[j])/1000,
            quantile(data[j],.1)/1000,quantile(data[j],.9)/1000)
    end
    flush(stdout)
    return data
end

function verify_scan!(io,kind,Nc,name,C,l,V,info;required=true)
    L,W = Float64.(Array(l)),Float64.(Array(V))
    k,batch = size(L)
    good = true
    for point in 1:batch
        D = Float64.(C[:,:,point])
        Q = W[:,:,point]
        delta = maximum(abs.(L[:,point]-eigvals(Symmetric(D),1:k)))
        residual = maximum(norm(D*Q[:,j]-L[j,point]*Q[:,j]) for j in 1:k)
        orth = norm(Q'Q-I)
        qualified = delta < 1e-4 && residual < 2e-4 && orth < 2e-4
        good &= qualified
        println(io,"$kind,$Nc,$batch,$name,$point,$delta,$residual,$orth,$(info[1,point]),$(info[2,point]),$(size(info,1)>=3 ? info[3,point] : 0),$qualified")
    end
    flush(io)
    if required
        @assert good "$kind Nc=$Nc batch=$batch $name failed accuracy gate"
    elseif !good
        println("accuracy: $kind Nc=$Nc batch=$batch $name has Float32 points outside the experimental gate; retained in accuracy.csv")
    end
end

function scan_main()
    confirm = "--confirm" in ARGS
    quick = "--quick" in ARGS
    Threads.nthreads() >= 16 || error("launch Julia with --threads=16 for the CPU batch comparison")
    samples = quick ? 5 : 21
    out = joinpath(@__DIR__,quick ? "results_scan_eigen_quick" : confirm ? "results_scan_eigen_confirm" : "results_scan_eigen")
    mkpath(out)
    cases = quick ? [(:wavelength,8)] : confirm ? [(:wavelength,32),(:wavelength,128),(:angle,128)] :
        [(:wavelength,1),(:wavelength,8),(:wavelength,32),(:wavelength,128),(:angle,128)]
    open(joinpath(out,"environment.toml"),"w") do io
        sources = ["experimental/small_eigen.jl","experimental/batched_jacobi.jl",
            "experimental/davidson.jl","experimental/davidson_scan.jl","experimental/cpu_scan.jl",
            "experimental/te_scan.jl","rcwa_CUDA.jl","benchmarks/scan_eigen.jl"]
        TOML.print(io,Dict("julia"=>string(VERSION),"cuda"=>string(pkgversion(CUDA)),
            "gpu"=>CUDA.name(CUDA.device()),"blas"=>string(BLAS.get_config()),
            "julia_threads"=>Threads.nthreads(),"samples"=>samples,"warmups"=>5,"N"=>40,
            "unit"=>"microseconds per complete batch","restart_interval"=>16,
            "parameters"=>"p=1 f=.37 d=.21 nr=1.65 ng=1.1 n1=1 n2=1.2; wavelength scan .68:.74 at theta .11; angle scan .08:.14 at wavelength .71",
            "timing"=>"Randomized interleaved wall time; synchronize after entire job, not per eigen point. Includes final status check for GPU checked jobs. BLAS changes, pre-call GC/sync, compilation excluded. CPU pure uses host input; roundtrip has bulk GPU-to-CPU input and bulk output upload. Output reuse jobs reuse output storage. Warm history reset each sample. Whole RCWA includes assembly, allocating checked eigensolver, mode cropping and sequential propagation; output DR/DT remains on GPU. GPU clocks not locked.",
            "sha256"=>Dict(file=>bytes2hex(sha256(read(joinpath(@__DIR__,"..",file)))) for file in sources)))
    end
    raw,summary,checks = [open(joinpath(out,f),"w") for f in ("samples.csv","summary.csv","accuracy.csv")]
    println(raw,"stage,scan,Nc,batch,method,sample,us")
    println(summary,"stage,scan,Nc,batch,method,median_us,p10_us,p90_us")
    println(checks,"scan,Nc,batch,method,point,value_error,absolute_residual,orthogonality,status,iterations,warm,qualified")
    function record(stage,kind,Nc,batch,jobs;count=samples)
        println("$stage $kind Nc=$Nc batch=$batch")
        data = scan_timed_jobs(jobs;samples=count)
        for (j,(name,_,_)) in enumerate(jobs)
            d = data[j]
            println(summary,"$stage,$kind,$Nc,$batch,$name,$(median(d)),$(quantile(d,.1)),$(quantile(d,.9))")
            for (i,t) in enumerate(d)
                println(raw,"$stage,$kind,$Nc,$batch,$name,$i,$t")
            end
        end
        flush(raw);flush(summary)
    end
    try
        for (kind,batch) in cases, Nc in (1,5,9)
            _,wl,theta = scan_inputs(batch;kind=kind)
            A = te_scan_matrices(1f0,.37f0,1.65f0,1.1f0,1f0,wl,theta,40)
            C = Array(A) # identical bit pattern for CPU, GPU and Float64 reference
            k,rows = 2Nc+1,(41-Nc):(41+Nc)
            bj = BatchJacobiWorkspace(81,k,rows,batch)
            jacobi_batch!(bj,A); check_batch_convergence(bj)
            allV = zeros(Float32,81,k,batch)
            for firstrow in 1:19:81
                rr = firstrow:min(81,firstrow+18)
                fullws = BatchJacobiWorkspace(81,k,rr,batch)
                jacobi_batch!(fullws,A); check_batch_convergence(fullws)
                allV[rr,:,:] .= Array(fullws.vectors)
            end
            verify_scan!(checks,kind,Nc,"batch_jacobi",C,bj.values,allV,Array(bj.info))
            cpul,cpuv = cpu_scan(C,k,1:81;workers=1)
            verify_scan!(checks,kind,Nc,"cpu_mkl",C,cpul,cpuv,zeros(Int32,2,batch);required=false)
            cpuL,cpuV = zeros(Float32,k,batch),zeros(Float32,k,k,batch)
            cpu_rt(workers) = begin
                l,v = cpu_scan(Array(A),k,rows;workers=workers)
                (CuArray(l),CuArray(v))
            end
            jobs = [("cpu_reuse_w1_blas1",()->cpu_scan!(cpuL,cpuV,C,k,rows;workers=1),1),
                ("cpu_reuse_w1_blas4",()->cpu_scan!(cpuL,cpuV,C,k,rows;workers=1),4),
                ("cpu_reuse_w4_blas1",()->cpu_scan!(cpuL,cpuV,C,k,rows;workers=4),1),
                ("cpu_reuse_w8_blas1",()->cpu_scan!(cpuL,cpuV,C,k,rows;workers=8),1),
                ("cpu_reuse_w16_blas1",()->cpu_scan!(cpuL,cpuV,C,k,rows;workers=16),1),
                ("cpu_roundtrip_w1_blas1",()->cpu_rt(1),1),
                ("cpu_roundtrip_w1_blas4",()->cpu_rt(1),4),
                ("cpu_roundtrip_w4_blas1",()->cpu_rt(4),1),
                ("cpu_roundtrip_w8_blas1",()->cpu_rt(8),1),
                ("cpu_roundtrip_w16_blas1",()->cpu_rt(16),1),
                ("jacobi_batch_reuse_checked",()->(jacobi_batch!(bj,A);check_batch_convergence(bj)),1),
                ("jacobi_batch_alloc_checked",()->jacobi_batch(A,k,rows),1)]
            singleA = [CuArray(C[:,:,point]) for point in 1:batch]
            single = [JacobiWorkspace(81,k,rows;compact=true) for _ in 1:batch]
            sequential() = begin
                for point in 1:batch
                    jacobi!(single[point],singleA[point])
                end
                for point in 1:batch
                    check_convergence(single[point])
                end
            end
            push!(jobs,("jacobi_sequential_checked",sequential,1))
            if k <= 11
                dw = DavidsonScanWorkspace(81,k,batch)
                for warm in (false,true)
                    name = warm ? "davidson_warm" : "davidson_cold"
                    davidson_scan!(dw,A;warm=warm)
                    info = check_davidson_scan(dw)
                    verify_scan!(checks,kind,Nc,name,C,dw.values,dw.vectors,info)
                    run_scan() = begin
                        davidson_scan!(dw,A;warm=warm)
                        check_davidson_scan(dw)
                        (dw.values,dw.vectors[rows,:,:])
                    end
                    push!(jobs,(name,run_scan,1))
                end
            end
            record("eigen",kind,Nc,batch,jobs)
            if batch in (quick ? (8,) : (32,128))
                args = (1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,wl,theta,40,Nc)
                fulljobs = [("cpu_scan_w1_blas1",()->fast_rcwa_TE_scan(args...;workers=1),1),
                    ("cpu_scan_w1_blas4",()->fast_rcwa_TE_scan(args...;workers=1),4),
                    ("cpu_scan_w4_blas1",()->fast_rcwa_TE_scan(args...;workers=4),1),
                    ("cpu_scan_w8_blas1",()->fast_rcwa_TE_scan(args...;workers=8),1),
                    ("cpu_scan_w16_blas1",()->fast_rcwa_TE_scan(args...;workers=16),1),
                    ("jacobi_batch",()->fast_rcwa_TE_scan(args...;backend=:jacobi),1)]
                if k <= 11
                    push!(fulljobs,("davidson_warm",()->fast_rcwa_TE_scan(args...;backend=:davidson_warm),1))
                end
                record("rcwa",kind,Nc,batch,fulljobs;count=quick ? 5 : 11)
            end
        end
    finally
        close(raw);close(summary);close(checks)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    "--smoke" in ARGS ? scan_smoke() : scan_main()
end
