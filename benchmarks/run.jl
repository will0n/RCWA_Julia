using CUDA, LinearAlgebra, Statistics, Random, Printf, SHA, TOML

const ROOT = dirname(@__DIR__)
const OUT = joinpath(@__DIR__, "results")
mkpath(OUT)
CUDA.allowscalar(false)
BLAS.set_num_threads(4)

function load_variant(name, source)
    mod = Module(name)
    Base.include_string(mod, source, joinpath(ROOT, string(name, ".jl")))
    return mod
end

original = replace(read(joinpath(OUT, "baseline_original.jl"), String), "\r\n" => "\n")
# Compatibility repairs only: keep the original precision, dense Q products,
# separate eigvals/eigvecs, and repeated solves in the runnable baseline.
baseline = replace(original,
    "kx = @. n1 * sin(θ) - cu(Int32(-N):Int32(N)) * (λ/p)" =>
        "orders = CuArray(collect(-N:N))\n    kx0, step = n1*sin(θ), λ/p\n    kx = @. kx0 - orders*step",
    "Q = CUDA.Diagonal(q)" => "Q = Diagonal(CuArray(q))",
    "(E\\KX)" => "(E\\CuArray(KX))",
    "CUDA.@allowscalar EE = @views E[1:M,1:M]" => "EE = CuArray(@view E[1:M,1:M])")

single = replace(baseline,
    "y::ComplexF64" => "y::ComplexF32",
    "k0 = 2*pi/λ" => "k0 = 2f0*Float32(pi)/λ",
    "1.0im" => "ComplexF32(0, 1)",
    "complex.(zeros(2*M))" => "zeros(ComplexF32, 2*M)",
    "complex.(zeros(M))" => "zeros(ComplexF32, M)",
    "Vinca = zeros(M)" => "Vinca = zeros(ComplexF32, M)",
    "complex(1.0)" => "one(ComplexF32)")

scaled = replace(single,
    "Q = Diagonal(CuArray(q))" => "q_gpu = CuArray(q)",
    "Q = CuArray(Diagonal(q))" => "q_gpu = CuArray(q)",
    "V = W*Q" => "V = W .* reshape(q_gpu, 1, :)",
    "V = (E\\W)*Q" => "V = (E\\W) .* reshape(q_gpu, 1, :)",
    "V = (EE\\W)*Q" => "V = (EE\\W) .* reshape(q_gpu, 1, :)",
    "X = Diagonal(exp.(-k0*d.*CuArray(q)))" => "X = Diagonal(exp.(-k0*d.*q_gpu))")

sources = ["baseline" => baseline, "single" => single, "scaled" => scaled,
           "optimized" => read(joinpath(ROOT, "rcwa_CUDA.jl"), String)]
variants = [(name, load_variant(Symbol("Bench_", name), source)) for (name, source) in sources]
raw_module = load_variant(:Bench_original, original)
# Reuse the independent Float64 reference without executing its GPU test suite.
include(joinpath(ROOT, "test", "reference_rcwa.jl"))
# Includes may change the BLAS provider (MKL); pin threads after loading all variants.
BLAS.set_num_threads(4)

metadata = Dict("julia" => string(VERSION), "cuda_jl" => string(pkgversion(CUDA)),
    "device" => CUDA.name(CUDA.device()), "blas_threads" => BLAS.get_num_threads(),
    "blas" => string(BLAS.get_config()), "samples" => 21,
    "baseline_sha256" => bytes2hex(sha256(original)),
    "optimized_sha256" => bytes2hex(sha256(sources[end].second)),
    "timing" => "wall clock; five warmups; synchronize before/after; randomized variant order; median and p10/p90",
    "baseline_repairs" => ["Upload kx", "Upload TE diagonal q", "Materialize GPU diagonal solve RHS", "Materialize truncated GPU solve matrix"])
raw_status = Dict{String,String}()
for fname in (:rcwa_TE, :rcwa_TM, :fast_rcwa_TE, :fast_rcwa_TM)
    args = (1f0, .37f0, .21f0, 1.65f0, 1.1f0, 1f0, 1.2f0, .71f0, .11f0, Int32(2))
    startswith(string(fname), "fast") && (args = (args..., Int32(1)))
    try
        Base.invokelatest(getfield(raw_module, fname), args...)
        CUDA.synchronize()
        raw_status[string(fname)] = "ran"
    catch err
        raw_status[string(fname)] = first(sprint(showerror, err), 800)
    end
end
metadata["unmodified_source_status"] = raw_status
open(joinpath(OUT, "environment.toml"), "w") do io
    TOML.print(io, metadata)
end
open(joinpath(OUT, "versioninfo.txt"), "w") do io
    CUDA.versioninfo(io)
end
for (name, source) in sources
    write(joinpath(OUT, name*".jl"), source)
end

function call_sync(fn, args)
    result = fn(args...)
    CUDA.synchronize()
    return result
end

function run_benchmarks()
    rng = MersenneTwister(41)
    raw = open(joinpath(OUT, "samples.csv"), "w")
    summary = open(joinpath(OUT, "summary.csv"), "w")
    println(raw, "function,N,Nc,variant,sample,ms")
    println(summary, "function,N,Nc,variant,median_ms,p10_ms,p90_ms,speedup,max_abs_delta,energy_error,fp64_max_abs_error")
    try
        for N in (8, 32, 64, 128), fname in (:rcwa_TE, :rcwa_TM, :fast_rcwa_TE, :fast_rcwa_TM)
            fast = startswith(string(fname), "fast")
            Nc = fast ? max(2, N÷2) : N
            args = (1f0, .37f0, .21f0, 1.65f0, 1.1f0, 1f0, 1.2f0, .71f0, .11f0, Int32(N))
            fast && (args = (args..., Int32(Nc)))
            ref64_r, ref64_t = reference_rcwa(endswith(string(fname), "TM"), args[1:10]; Nc=fast ? Nc : nothing)
            # Historical snapshots have no factorization keyword. Pin the
            # current TM implementation to the same strict discretization.
            funcs = [let fn = getfield(mod, fname)
                name == "optimized" && endswith(string(fname), "TM") ?
                    ((a...)->fn(a...; factorization=:strict)) : fn
            end for (name, mod) in variants]
            outputs = []
            for fn in funcs
                for _ in 1:4
                    call_sync(fn, args)
                end
                dr, dt = call_sync(fn, args)
                push!(outputs, (Array(dr), Array(dt)))
            end
            measurements = [Float64[] for _ in funcs]
            for sample in 1:21
                for v in randperm(rng, length(funcs))
                    # GC is excluded consistently; CUDA's memory pool remains warm.
                    GC.gc(false)
                    CUDA.synchronize()
                    start = time_ns()
                    call_sync(funcs[v], args)
                    ms = (time_ns()-start)/1e6
                    push!(measurements[v], ms)
                    println(raw, "$fname,$N,$Nc,$(variants[v][1]),$sample,$ms")
                end
            end
            base_time = median(measurements[1])
            for v in eachindex(funcs)
                r, t = outputs[v]
                ref_r, ref_t = outputs[1]
                delta = max(maximum(abs.(r-ref_r)), maximum(abs.(t-ref_t)))
                energy = abs(sum(Float64.(r))+sum(Float64.(t))-1)
                error64 = max(maximum(abs.(r-ref64_r)), maximum(abs.(t-ref64_t)))
                med = median(measurements[v])
                row = "$fname,$N,$Nc,$(variants[v][1]),$med,$(quantile(measurements[v],.1)),$(quantile(measurements[v],.9)),$(base_time/med),$delta,$energy,$error64"
                println(summary, row)
                flush(summary)
            end
            flush(raw)
            @printf("%s N=%d Nc=%d baseline=%.3f ms optimized=%.3f ms speedup=%.2fx\n",
                fname, N, Nc, base_time, median(measurements[end]), base_time/median(measurements[end]))
            flush(stdout)
        end
    finally
        close(raw)
        close(summary)
    end
end

Base.invokelatest(run_benchmarks)
