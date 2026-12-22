using CUDA, LinearAlgebra, MKL, Statistics, Random, Printf, TOML
include(joinpath(@__DIR__, "..", "rcwa_CUDA.jl"))
const THRESHOLD = "--threshold" in ARGS
const CONFIRM = "--confirm" in ARGS
const REPEATS = CONFIRM ? 10 : 1
const ORDERS = CONFIRM ? (40,80,99) : THRESHOLD ? (62,63,64,65,70,80,99) : (8,20,40,60,80,99)
const THREAD_COUNTS = (THRESHOLD || CONFIRM) ? (4,) : (1,4)
const OUT = joinpath(@__DIR__, CONFIRM ? "results_eigen_confirm" : THRESHOLD ? "results_eigen_threshold" : "results_eigen_cpu_gpu")
mkpath(OUT)
CUDA.allowscalar(false)

function te_matrix(N)
    p, f, nr, ng, n1, wavelength, theta = 1f0, .37f0, 1.65f0, 1.1f0, 1f0, .71f0, .11f0
    coeff = [nr^2*f+ng^2*(1-f); [(nr^2-ng^2)*sinc(f*i)*f for i=1:2N]]
    E = cuda_toeplitz(coeff, coeff)
    orders = CuArray(collect(Int32(-N):Int32(N)))
    kx0, step = n1*sin(theta), wavelength/p
    kx = @. kx0-orders*step
    A = Diagonal(kx.^2)-E
    CUDA.synchronize()
    return A, Array(A)
end

cpu_full(A) = eigen(Symmetric(A))
cpu_dc(A) = eigen(Symmetric(A); alg=LinearAlgebra.DivideAndConquer())
gpu_full(A) = eigen(Symmetric(A))
function cpu_roundtrip(A)
    F = eigen(Symmetric(Array(A)))
    return CuArray(F.values), CuArray(F.vectors)
end
cpu_partial(A, k) = eigen(Symmetric(A), 1:k)
function cpu_partial_roundtrip(A, k, rows)
    F = eigen(Symmetric(Array(A)), 1:k)
    return CuArray(F.values), CuArray(F.vectors[rows, :])
end
function gpu_select(A, k, rows)
    F = eigen(Symmetric(A))
    return F.values[1:k], F.vectors[rows, 1:k]
end

function sample_jobs(jobs, rng, raw, summary, kind, N, Nc, threads)
    # Each job holds a name, a callable, and whether to synchronize AFTER it.
    # Pure CPU eigen timings must not include a GPU synchronization call.
    for (_, fn, gpu) in jobs
        for _ in 1:5
            fn()
            gpu && CUDA.synchronize()
        end
    end
    samples = [Float64[] for _ in jobs]
    for sample in 1:31
        for j in randperm(rng, length(jobs))
            name, fn, gpu = jobs[j]
            GC.gc(false)
            CUDA.synchronize()
            start = time_ns()
            for _ in 1:REPEATS
                fn()
                gpu && CUDA.synchronize()
            end
            elapsed = (time_ns()-start)/1e6/REPEATS
            push!(samples[j], elapsed)
            println(raw, "$kind,$N,$Nc,$threads,$name,$sample,$elapsed")
        end
    end
    for (j, (name, _, _)) in enumerate(jobs)
        values = samples[j]
        println(summary, "$kind,$N,$(2N+1),$Nc,$threads,$name,$(median(values)),$(quantile(values,.1)),$(quantile(values,.9))")
    end
    flush(raw)
    flush(summary)
    println(kind, " N=", N, " Nc=", Nc, " threads=", threads, " ",
        join(["$(jobs[j][1])=$(round(median(samples[j]); digits=4))ms" for j in eachindex(jobs)], " "))
    flush(stdout)
end

function run_eigen_benchmarks()
    rng = MersenneTwister(9872)
    open(joinpath(OUT, "environment.toml"), "w") do io
        TOML.print(io, Dict("julia" => string(VERSION), "cuda_jl" => string(pkgversion(CUDA)),
            "gpu" => CUDA.name(CUDA.device()), "blas" => string(BLAS.get_config()),
            "cpu_algorithm" => "Julia 1.12 default RobustRepresentations / MKL ssyevr",
            "cpu_dc_algorithm" => "MKL ssyevd / DivideAndConquer",
            "gpu_algorithm" => "CUDA.jl eigen(Symmetric(CuArray)) / cuSOLVER Ssyevd",
            "dtype" => "Float32", "warmups" => 5, "samples" => 31, "calls_per_sample" => REPEATS,
            "threads" => collect(THREAD_COUNTS), "N" => collect(ORDERS), "partial_N" => 40, "Nc" => (THRESHOLD || CONFIRM) ? Int[] : [1,3,5,9],
            "parameters" => "p=1,f=.37,nr=1.65,ng=1.1,n1=1,wavelength=.71,theta=.11 rad",
            "timing" => "Wall clock, randomized job order. GPU work synchronized. Matrix assembly, GC, initial sync and validation excluded. Full/partial pure CPU inputs on CPU; pure GPU inputs on GPU. Roundtrip starts with A on GPU and ends with values/vectors on GPU."))
    end
    raw = open(joinpath(OUT, "samples.csv"), "w")
    summary = open(joinpath(OUT, "summary.csv"), "w")
    accuracy = open(joinpath(OUT, "accuracy.csv"), "w")
    println(raw, "kind,N,Nc,threads,method,sample,ms")
    println(summary, "kind,N,matrix_size,Nc,threads,method,median_ms,p10_ms,p90_ms")
    println(accuracy, "N,threads,cpu_residual,gpu_residual,cpu_orthogonality,gpu_orthogonality,max_eigenvalue_delta")
    try
        for threads in THREAD_COUNTS
            BLAS.set_num_threads(threads)
            for N in ORDERS
                Agpu, Acpu = te_matrix(N)
                jobs = [("cpu_mrrr", () -> cpu_full(Acpu), false),
                        ("cpu_dc", () -> cpu_dc(Acpu), false),
                        ("gpu_dc", () -> gpu_full(Agpu), true),
                        ("cpu_roundtrip", () -> cpu_roundtrip(Agpu), true)]
                sample_jobs(jobs, rng, raw, summary, "full", N, N, threads)
                Fc, Fg = cpu_full(Acpu), gpu_full(Agpu)
                CUDA.synchronize()
                lc, wc = Float64.(Fc.values), Float64.(Fc.vectors)
                lg, wg = Float64.(Array(Fg.values)), Float64.(Array(Fg.vectors))
                A64 = Float64.(Acpu)
                rc = norm(A64*wc-wc*Diagonal(lc))/(norm(A64)*norm(wc))
                rg = norm(A64*wg-wg*Diagonal(lg))/(norm(A64)*norm(wg))
                oc, og = norm(wc'*wc-I)/sqrt(2N+1), norm(wg'*wg-I)/sqrt(2N+1)
                @assert max(rc,rg) < 1e-5
                @assert max(oc,og) < 1e-4
                println(accuracy, "$N,$threads,$rc,$rg,$oc,$og,$(maximum(abs.(lc-lg)))")
                flush(accuracy)
            end
            (THRESHOLD || CONFIRM) && continue
            N = 40
            Agpu, Acpu = te_matrix(N)
            for Nc in (1,3,5,9)
                k = 2Nc+1
                rows = (N+1-Nc):(N+1+Nc)
                jobs = [("cpu_partial", () -> cpu_partial(Acpu, k), false),
                        ("cpu_partial_roundtrip", () -> cpu_partial_roundtrip(Agpu, k, rows), true),
                        ("gpu_full_select", () -> gpu_select(Agpu, k, rows), true)]
                sample_jobs(jobs, rng, raw, summary, "partial", N, Nc, threads)
            end
        end
    finally
        close(raw)
        close(summary)
        close(accuracy)
    end
end

Base.invokelatest(run_eigen_benchmarks)
