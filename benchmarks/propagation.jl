# julia --threads=16 benchmarks/propagation.jl [--quick]
using CUDA, LinearAlgebra, Statistics, Random, Printf, TOML, SHA
include(joinpath(@__DIR__,"..","rcwa_CUDA.jl"))
include(joinpath(@__DIR__,"pointwise_te.jl"))
include(joinpath(@__DIR__,"..","test","reference_rcwa.jl"))

function propagation_bench()
    CUDA.functional() || error("A functional CUDA device is required")
    CUDA.allowscalar(false)
    quick = "--quick" in ARGS
    workers = min(16,Threads.nthreads())
    BLAS.set_num_threads(1)
    warmups, samples = quick ? (1,3) : (3,9)
    out = quick ? mktempdir(;cleanup=false) : joinpath(@__DIR__,"results_propagation")
    mkpath(out)
    files = ["rcwa_CUDA.jl","te_propagation_kernels.jl","experimental/te_scan.jl","experimental/cpu_scan.jl",
             "experimental/small_eigen.jl","common/jacobi_kernel.jl","experimental/batched_jacobi.jl",
             "experimental/ipt.jl","experimental/ipt_kernel.jl",
             "benchmarks/pointwise_te.jl","benchmarks/propagation.jl","test/reference_rcwa.jl"]
    open(joinpath(out,"environment.toml"),"w") do io
        TOML.print(io,Dict("julia"=>string(VERSION),"cuda"=>string(pkgversion(CUDA)),
            "gpu"=>CUDA.name(CUDA.device()),"blas"=>string(BLAS.get_config()),
            "threads"=>Threads.nthreads(),"workers"=>workers,"blas_threads"=>1,
            "warmups"=>warmups,"samples"=>samples,"baseline_commit"=>"e1dbd3c",
            "N"=>40,"timing"=>"Randomized interleaved wall time, synchronized after each call. Inputs and precomputed modes prepared outside propagation-only timing. Full scans include assembly and eigensolve. Each backend is paired with its own baseline.",
            "parameters"=>"p=1, f=.37, d=.21, nr=1.65, ng=1.1, n1=1, n2=1.2. Wavelength .68-.74 at angle .11, angle .08-.14 at wavelength .71. Single point (.71,.11).",
            "sha256"=>Dict(f=>bytes2hex(sha256(read(joinpath(@__DIR__,"..",f)))) for f in files)))
    end
    raw, summary, errors = [open(joinpath(out,f),"w") for f in
                           ("samples.csv","summary.csv","accuracy.csv")]
    println(raw,"stage,scan,Nc,batch,method,sample,us")
    println(summary,"stage,scan,Nc,batch,method,median_us,p10_us,p90_us")
    println(errors,"stage,scan,Nc,batch,method,point,DR_vs_old,DT_vs_old,DR_vs_ref,DT_vs_ref,energy_error,old_DR_vs_ref,old_DT_vs_ref,old_energy_error,pass_old,pass_ref")
    rng = MersenneTwister(73481)
    function record(stage,scan,nc,n,jobs)
        println("Timing $stage $scan Nc=$nc batch=$n")
        flush(stdout)
        for (_,fn) in jobs, _ in 1:warmups
            fn(); CUDA.synchronize()
        end
        times = [Float64[] for _ in jobs]
        for sample in 1:samples, j in randperm(rng,length(jobs))
            GC.gc(false); CUDA.synchronize()
            t = time_ns()
            jobs[j][2](); CUDA.synchronize()
            push!(times[j],(time_ns()-t)/1000)
        end
        for (j,(name,_)) in enumerate(jobs)
            t = times[j]
            for (i,v) in enumerate(t)
                println(raw,"$stage,$scan,$nc,$n,$name,$i,$v")
            end
            println(summary,"$stage,$scan,$nc,$n,$name,$(median(t)),$(quantile(t,.1)),$(quantile(t,.9))")
        end
        flush(raw); flush(summary)
    end
    function as_matrix(x)
        a = Float64.(Array(x))
        ndims(a)==1 ? reshape(a,:,1) : a
    end
    matches(a,b) = isapprox(a,b;atol=2e-5,rtol=5e-4)
    function compare(stage,scan,nc,n,name,output,old,refs)
        R,T = as_matrix.(output)
        O,P = as_matrix.(old)
        for i in 1:n
            rr,tt = refs[i]
            dr = maximum(abs.(R[:,i]-O[:,i]))
            dt = maximum(abs.(T[:,i]-P[:,i]))
            er = maximum(abs.(R[:,i]-rr))
            et = maximum(abs.(T[:,i]-tt))
            e = abs(sum(R[:,i])+sum(T[:,i])-1)
            oer = maximum(abs.(O[:,i]-rr))
            oet = maximum(abs.(P[:,i]-tt))
            oe = abs(sum(O[:,i])+sum(P[:,i])-1)
            ok_old = matches(R[:,i],O[:,i]) && matches(T[:,i],P[:,i])
            ok_ref = matches(R[:,i],rr) && matches(T[:,i],tt)
            println(errors,"$stage,$scan,$nc,$n,$name,$i,$dr,$dt,$er,$et,$e,$oer,$oet,$oe,$ok_old,$ok_ref")
        end
        flush(errors)
    end
    try
        cases = quick ? [(:wavelength,8,5),(:angle,8,5)] :
            vcat([(kind,128,nc) for kind in (:wavelength,:angle) for nc in (1,5,9)],
                 [(:wavelength,n,5) for n in (1,8,32)])
        for (kind,n,nc) in cases
            wl = kind == :wavelength && n > 1 ? collect(range(.68f0,.74f0;length=n)) : fill(.71f0,n)
            theta = kind == :angle && n > 1 ? collect(range(.08f0,.14f0;length=n)) : fill(.11f0,n)
            args=(1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,wl,theta,40,nc)
            A=te_scan_matrices(1f0,.37f0,1.65f0,1.1f0,1f0,wl,theta,40)
            # Exactly the same GPU values and vectors for propagation-only jobs.
            l,v=te_scan_modes(A,nc;backend=:cpu,workers=workers)
            oldprop=()->pointwise_propagate_te_scan(args...,l,v)
            newprop=()->propagate_te_scan(args...,l,v)
            backends=(:cpu,:jacobi,:ipt)
            fulljobs=Tuple{String,Function}[]
            for backend in backends
                push!(fulljobs,("pointwise_$backend",()->pointwise_fast_rcwa_TE_scan(args...;backend,workers)))
                push!(fulljobs,("batched_$backend",()->fast_rcwa_TE(args...;eigensolver=backend,workers)))
            end
            scan=string(kind)
            record("propagation",scan,nc,n,[("pointwise",oldprop),("batched",newprop)])
            record("full",scan,nc,n,fulljobs)
            refs=[reference_rcwa(false,(1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,wl[i],theta[i],40);Nc=nc) for i in 1:n]
            old=oldprop()
            compare("propagation",scan,nc,n,"batched",newprop(),old,refs)
            for (j,backend) in enumerate(backends)
                compare("full",scan,nc,n,string(backend),fulljobs[2j][2](),fulljobs[2j-1][2](),refs)
            end
        end
        for nc in (quick ? (5,) : (1,5,9))
            scalar=(1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,.71f0,.11f0,Int32(40),Int32(nc))
            ref=reference_rcwa(false,scalar;Nc=nc)
            for backend in (:cpu,:jacobi,:ipt)
                oldscalar=()->pointwise_fast_rcwa_TE(scalar...;eigensolver=backend)
                newscalar=()->fast_rcwa_TE(scalar...;eigensolver=backend)
                record("scalar","single",nc,1,[("pointwise_$backend",oldscalar),("batched_$backend",newscalar)])
                compare("scalar","single",nc,1,string(backend),newscalar(),oldscalar(),[ref])
            end
        end
    finally
        close(raw);close(summary);close(errors)
    end
    println("Results: $out")
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    propagation_bench()
end
