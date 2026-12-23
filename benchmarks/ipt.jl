# Run: julia --threads=16 benchmarks/ipt.jl [--quick]
# Requires the same CUDA/MKL environment as scan_eigen.jl.
using CUDA, LinearAlgebra, Statistics, Random, Printf, TOML, SHA
include(joinpath(@__DIR__, "..", "rcwa_CUDA.jl"))
include(joinpath(@__DIR__, "scan_eigen.jl"))
include(joinpath(@__DIR__, "..", "test", "reference_rcwa.jl"))

function ipt_bench()
    CUDA.allowscalar(false)
    BLAS.set_num_threads(1)
    quick = "--quick" in ARGS
    samples, warmups = quick ? (3, 1) : (21, 5)
    batch = quick ? 8 : 128
    out = quick ? mktempdir(;cleanup=false) : joinpath(@__DIR__, "results_ipt")
    mkpath(out)
    open(joinpath(out, "environment.toml"), "w") do io
        TOML.print(io, Dict("julia"=>string(VERSION), "cuda"=>string(pkgversion(CUDA)),
            "gpu"=>CUDA.name(CUDA.device()), "blas"=>string(BLAS.get_config()),
            "threads"=>Threads.nthreads(), "blas_threads"=>1, "samples"=>samples,
            "warmups"=>warmups, "batch"=>batch, "N"=>40, "ipt_maxiter"=>12,
            "timing"=>"Wall microseconds; randomized interleaving, GPU synchronized. Allocations, status checks and output cropping included. Inputs resident on GPU; CPU paths include transfers. Whole scan outputs stay on GPU.",
            "accuracy"=>"Float64 reference of identical Float32 input matrix for eigenpairs; independent Float64 physical reference at the same Nc for DR/DT.",
            "source_sha256"=>Dict(f=>bytes2hex(sha256(read(joinpath(@__DIR__,"..",f)))) for f in
                ["rcwa_CUDA.jl","benchmarks/ipt.jl","benchmarks/scan_eigen.jl",
                 "experimental/small_eigen.jl","common/jacobi_kernel.jl","experimental/ipt.jl",
                 "experimental/ipt_kernel.jl","experimental/te_scan.jl",
                 "experimental/batched_jacobi.jl","test/reference_rcwa.jl"])))
    end
    raw = open(joinpath(out,"samples.csv"),"w")
    summary = open(joinpath(out,"summary.csv"),"w")
    accuracy = open(joinpath(out,"accuracy.csv"),"w")
    failures = open(joinpath(out,"failures.csv"),"w")
    println(failures,"stage,scan,Nc,batch,method,error")
    println(raw,"stage,scan,Nc,batch,method,sample,us")
    println(summary,"stage,scan,Nc,batch,method,median_us,p10_us,p90_us")
    println(accuracy,"scan,Nc,batch,method,point,value_error,residual,orthogonality,DR_error,DT_error,fallback")
    rng = MersenneTwister(4821)
    function record(stage, scan, nc, n, jobs)
        println("Timing $stage $scan Nc=$nc batch=$n")
        flush(stdout)
        active = trues(length(jobs))
        function attempt(j)
            try
                jobs[j][2](); CUDA.synchronize()
                return true
            catch e
                if jobs[j][1] != "davidson"
                    rethrow()
                end
                msg = replace(sprint(showerror,e), ',' => ';', '\n' => ' ')
                println(failures,"$stage,$scan,$nc,$n,$(jobs[j][1]),$msg")
                flush(failures)
                @warn "Davidson failed; excluding this case from timing" scan nc stage exception=e
                return false
            end
        end
        for j in eachindex(jobs), _ in 1:warmups
            active[j] || continue
            active[j] = attempt(j)
        end
        data = [Float64[] for _ in jobs]
        for sample in 1:samples, j in randperm(rng,length(jobs))
            active[j] || continue
            GC.gc(false); CUDA.synchronize()
            t = time_ns()
            active[j] = attempt(j)
            active[j] || continue
            push!(data[j], (time_ns()-t)/1000)
        end
        for (j,(name,_)) in enumerate(jobs)
            d = data[j]
            active[j] || continue
            for (i,t) in enumerate(d)
                println(raw,"$stage,$scan,$nc,$n,$name,$i,$t")
            end
            println(summary,"$stage,$scan,$nc,$n,$name,$(median(d)),$(quantile(d,.1)),$(quantile(d,.9))")
        end
        flush(raw); flush(summary)
    end
    function ipt_single(A,k,rows)
        SmallTEEigen.ipt(A,k,rows;maxiter=12)
    end
    function ipt_many(A,k,rows)
        SmallTEEigen.ipt_batch(A,k,rows;maxiter=12)
    end
    function check_modes(scan,nc,name,C,l,V,flags,drerr,dterr)
        L, W = Float64.(Array(l)), Float64.(Array(V))
        ndims(L)==1 && (L=reshape(L,:,1))
        ndims(W)==2 && (W=reshape(W,size(W,1),size(W,2),1))
        k,n = size(L)
        for p in 1:n
            A = Float64.(C[:,:,p]); Q = W[:,:,p]
            err = maximum(abs.(L[:,p]-eigvals(Symmetric(A),1:k)))
            res = maximum(norm(A*Q[:,j]-L[j,p]*Q[:,j]) for j in 1:k)
            orth = norm(Q'*Q-I)
            println(accuracy,"$scan,$nc,$n,$name,$p,$err,$res,$orth,$(drerr[p]),$(dterr[p]),$(flags[p])")
        end
        flush(accuracy)
    end
    function optical_errors(dr,dt,refs)
        R,T = Array(dr),Array(dt)
        ndims(R)==1 && (R=reshape(R,:,1); T=reshape(T,:,1))
        ([maximum(abs.(R[:,p]-refs[p][1])) for p in axes(R,2)],
         [maximum(abs.(T[:,p]-refs[p][2])) for p in axes(T,2)])
    end
    # Jacobi accumulates selected rows in shared memory. Split full-vector
    # accuracy checks to stay below the workspace's 48 KiB limit.
    function full_single(solver,A,k)
        l,v = solver(A,k,1:41)
        _,w = solver(A,k,42:81)
        l, vcat(Array(v),Array(w))
    end
    function full_jacobi(A,k,n)
        l,v = SmallTEEigen.jacobi_batch(A,k,1:41)
        _,w = SmallTEEigen.jacobi_batch(A,k,42:81)
        l, cat(Array(v),Array(w);dims=1), zeros(Int,n)
    end
    try
        for nc in (1,5,9)
            k, rows = 2nc+1,(41-nc):(41+nc)
            cpu_single = (A,k,r)->begin
                l,v = _te_cpu_modes(A,k,r)
                (CuArray(l),CuArray(v))
            end
            methods = Pair{String,Function}[
                "cpu" => cpu_single,
                "jacobi" => ((A,k,r)->SmallTEEigen.jacobi(A,k,r;compact=true)),
                "syevdx" => ((A,k,r)->PartialTEEigen.syevdx(A,k,r)),
                "ipt" => ipt_single]
            k<=11 && push!(methods,"davidson" => ((A,k,r)->PartialTEEigen.davidson(A,k,r)))
            for (label,wl,theta) in (("normal",.71f0,0f0),("oblique",.71f0,.11f0))
                args=(1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,wl,theta,Int32(40))
                A=te_scan_matrices(1f0,.37f0,1.65f0,1.1f0,1f0,[wl],[theta],40)
                C=Array(A); A2=CuArray(C[:,:,1])
                ref=[reference_rcwa(false,args;Nc=nc)]
                eigenjobs = Tuple{String,Function}[]
                fulljobs = Tuple{String,Function}[]
                for (name,solver) in methods
                    push!(eigenjobs,(name,()->solver(A2,k,rows)))
                    backend = name in ("cpu","jacobi","ipt") ? Symbol(name) : solver
                    full=()->fast_rcwa_TE(args...,Int32(nc);eigensolver=backend)
                    push!(fulljobs,(name,full))
                    # Full vectors are required for residual and orthogonality checks.
                    result = try
                        l,v = name=="jacobi" ? full_single(solver,A2,k) : solver(A2,k,1:81)
                        dr,dt=full()
                        (l,v,dr,dt)
                    catch e
                        name=="davidson" || rethrow()
                        msg=replace(sprint(showerror,e), ',' => ';', '\n' => ' ')
                        println(failures,"accuracy,$label,$nc,1,$name,$msg")
                        flush(failures)
                        @warn "Davidson accuracy check failed" label nc exception=e
                        pop!(eigenjobs); pop!(fulljobs)
                        continue
                    end
                    l,v,dr,dt=result
                    er,et=optical_errors(dr,dt,ref)
                    flag = if name=="ipt"
                        _,_,st=SmallTEEigen.ipt_batch(A,k,1:81;maxiter=12,return_status=true)
                        Int.(st)
                    else
                        [0]
                    end
                    check_modes(label,nc,name,C,l,v,flag,er,et)
                end
                record("eigen",label,nc,1,eigenjobs)
                record("full",label,nc,1,fulljobs)
            end
            for kind in (:wavelength,:angle)
                _,wl,theta=scan_inputs(batch;kind=kind)
                A=te_scan_matrices(1f0,.37f0,1.65f0,1.1f0,1f0,wl,theta,40)
                C=Array(A)
                workers=min(16,Threads.nthreads())
                cpu=()->begin
                    l,v=CPUScan.cpu_scan(Array(A),k,rows;workers=workers)
                    (CuArray(l),CuArray(v))
                end
                jac=()->SmallTEEigen.jacobi_batch(A,k,rows)
                ipt=()->ipt_many(A,k,rows)
                jobs=[("cpu",cpu),("jacobi",jac),("ipt",ipt)]
                record("eigen",string(kind),nc,batch,jobs)
                args=(1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,wl,theta,40,nc)
                fullcpu=()->fast_rcwa_TE_scan(args...;backend=:cpu,workers=workers)
                fulljac=()->fast_rcwa_TE_scan(args...;backend=:jacobi)
                fullipt=()->fast_rcwa_TE_scan(args...;backend=:ipt)
                record("full",string(kind),nc,batch,[("cpu",fullcpu),("jacobi",fulljac),("ipt",fullipt)])
                refs=[reference_rcwa(false,(1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,wl[p],theta[p],40);Nc=nc) for p in 1:batch]
                for (name,full) in (("cpu",fullcpu),("jacobi",fulljac),("ipt",fullipt))
                    dr,dt=full()
                    er,et=optical_errors(dr,dt,refs)
                    l,v,flags = if name=="ipt"
                        SmallTEEigen.ipt_batch(A,k,1:81;maxiter=12,return_status=true)
                    elseif name=="jacobi"
                        full_jacobi(A,k,batch)
                    else
                        ll,vv=CPUScan.cpu_scan(C,k,1:81;workers=workers)
                        (ll,vv,zeros(Int,batch))
                    end
                    check_modes(string(kind),nc,name,C,l,v,flags,er,et)
                end
            end
        end
    finally
        close(raw); close(summary); close(accuracy); close(failures)
    end
    println("Results: $out")
end

abspath(PROGRAM_FILE)==(@__FILE__) && ipt_bench()
