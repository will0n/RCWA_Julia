using CUDA, LinearAlgebra, Statistics, Random, Printf, SHA, TOML, Test

const ROOT = dirname(@__DIR__)
const OUT = joinpath(@__DIR__, "results_n40_small_nc")
mkpath(OUT)
CUDA.allowscalar(false)
const BASE_SOURCE = read(joinpath(@__DIR__, "results", "baseline.jl"), String)
const OPT_SOURCE = read(joinpath(ROOT, "rcwa_CUDA.jl"), String)
const BASE = Module(:SmallNcBaseline)
const OPT = Module(:SmallNcOptimized)
Base.include_string(BASE, BASE_SOURCE, "baseline.jl")
Base.include_string(OPT, OPT_SOURCE, "optimized.jl")
BLAS.set_num_threads(4)
test_ast = Meta.parseall(read(joinpath(ROOT, "test", "runtests.jl"), String))
reference_def = only(filter(ex -> ex isa Expr && ex.head == :function &&
    ex.args[1] isa Expr && ex.args[1].head == :call &&
    ex.args[1].args[1] == :reference_rcwa, test_ast.args))
Core.eval(@__MODULE__, reference_def)
write(joinpath(OUT, "baseline.jl"), BASE_SOURCE)
write(joinpath(OUT, "optimized.jl"), OPT_SOURCE)
open(joinpath(OUT, "environment.toml"), "w") do io
    TOML.print(io, Dict("julia" => string(VERSION), "cuda_jl" => string(pkgversion(CUDA)),
        "device" => CUDA.name(CUDA.device()), "blas_threads" => BLAS.get_num_threads(),
        "N" => 40, "Nc" => collect(0:9), "warmups" => 5, "samples" => 21,
        "parameters" => "p=1,f=.37,d=.21,nr=1.65,ng=1.1,n1=1,n2=1.2,wavelength=.71,theta=.11 rad",
        "baseline_sha256" => bytes2hex(sha256(BASE_SOURCE)),
        "optimized_sha256" => bytes2hex(sha256(OPT_SOURCE)),
        "baseline" => "Original version with only GPU compatibility fixes, identical GPU kx construction",
        "timing" => "Synchronized wall clock, randomized baseline/optimized order; GC outside measurement"))
end

function call_sync(fn, args)
    result = fn(args...)
    CUDA.synchronize()
    return result
end

function run_small_nc()
    args = (1f0, .37f0, .21f0, 1.65f0, 1.1f0, 1f0, 1.2f0, .71f0, .11f0, Int32(40))
    rng = MersenneTwister(6040)
    names = ("baseline", "optimized")
    raw = open(joinpath(OUT, "samples.csv"), "w")
    summary = open(joinpath(OUT, "summary.csv"), "w")
    println(raw, "function,N,Nc,variant,sample,ms")
    println(summary, "function,N,Nc,variant,median_ms,p10_ms,p90_ms,speedup,max_abs_delta,fp64_truncated_error,energy_error,full_retained_error,full_R_total_error,full_T_total_error,full_omitted_power,zero_order_error")
    try
        @testset "N=40 small Nc GPU validation" begin
            for tm in (false, true)
                fname = tm ? :fast_rcwa_TM : :fast_rcwa_TE
                full_r, full_t = reference_rcwa(tm, args)
                funcs = (getfield(BASE, fname), getfield(OPT, fname))
                for Nc in 0:9
                    case_args = (args..., Int32(Nc))
                    ref_r, ref_t = reference_rcwa(tm, args; Nc=Nc)
                    outputs = []
                    @testset "$fname Nc=$Nc" begin
                        for fn in funcs
                            for _ in 1:4
                                call_sync(fn, case_args)
                            end
                            dr, dt = call_sync(fn, case_args)
                            @test dr isa CuArray{Float32,1}
                            @test dt isa CuArray{Float32,1}
                            r, t = Array(dr), Array(dt)
                            @test length(r) == length(t) == 2Nc+1
                            @test all(isfinite, r) && all(isfinite, t)
                            @test r ≈ ref_r rtol=5e-4 atol=2e-5
                            @test t ≈ ref_t rtol=5e-4 atol=2e-5
                            push!(outputs, (r, t))
                        end
                    end
                    measurements = [Float64[], Float64[]]
                    for sample in 1:21
                        for v in randperm(rng, 2)
                            GC.gc(false)
                            CUDA.synchronize()
                            start = time_ns()
                            call_sync(funcs[v], case_args)
                            ms = (time_ns()-start)/1e6
                            push!(measurements[v], ms)
                            println(raw, "$fname,40,$Nc,$(names[v]),$sample,$ms")
                        end
                    end
                    base_time = median(measurements[1])
                    rows = (41-Nc):(41+Nc)
                    omitted = sum(full_r)+sum(full_t)-sum(full_r[rows])-sum(full_t[rows])
                    for v in 1:2
                        r, t = outputs[v]
                        r0, t0 = outputs[1]
                        delta = max(maximum(abs.(r-r0)), maximum(abs.(t-t0)))
                        err64 = max(maximum(abs.(r-ref_r)), maximum(abs.(t-ref_t)))
                        energy = abs(sum(Float64.(r))+sum(Float64.(t))-1)
                        full_err = max(maximum(abs.(r-full_r[rows])), maximum(abs.(t-full_t[rows])))
                        rerr, terr = abs(sum(Float64.(r))-sum(full_r)), abs(sum(Float64.(t))-sum(full_t))
                        zeroerr = max(abs(r[Nc+1]-full_r[41]), abs(t[Nc+1]-full_t[41]))
                        med = median(measurements[v])
                        println(summary, "$fname,40,$Nc,$(names[v]),$med,$(quantile(measurements[v],.1)),$(quantile(measurements[v],.9)),$(base_time/med),$delta,$err64,$energy,$full_err,$rerr,$terr,$omitted,$zeroerr")
                    end
                    flush(summary)
                    flush(raw)
                    @printf("%s Nc=%d baseline=%.3f ms optimized=%.3f ms speedup=%.2fx\n",
                        fname, Nc, base_time, median(measurements[2]), base_time/median(measurements[2]))
                    flush(stdout)
                end
            end
        end
    finally
        close(raw)
        close(summary)
    end
end

Base.invokelatest(run_small_nc)
