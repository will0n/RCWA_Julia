# Run with --project=. on CUDA/MKL hosts or --project=apple on macOS.
using Test, LinearAlgebra

const ROOT = dirname(@__DIR__)
const BACKENDS = Sys.isapple() ?
    ((:RCWA_Appl, "rcwa_appl.jl"), (:RCWA_Metal, "rcwa_metal.jl")) :
    ((:RCWA_MKL, "rcwa_MKL.jl"), (:RCWA_CUDA, "rcwa_CUDA.jl"))

function load_backend!(scope, file; via_string=false)
    path = joinpath(ROOT,file)
    if via_string
        Base.include_string(scope,read(path,String),path)
    else
        Base.include(scope,path)
    end
end

function fields_agree(a,b)
    all(isapprox(Array(x),Array(y);atol=2e-5,rtol=5e-4) for (x,y) in zip(a,b))
end

@testset "Backend namespaces and legacy entry points" begin
    args = (1f0,.37f0,.21f0,1.65f0,1.1f0,1f0,1.2f0,.71f0,.11f0)
    for (name,file) in BACKENDS
        scope = Module(gensym(:Standalone))
        load_backend!(scope,file;via_string=true)
        # These modules are created inside a test function, after its world age.
        original = Base.invokelatest(getfield,scope,name)
        load_backend!(scope,file)
        Base.invokelatest() do
            @test original === getfield(scope,name)
            @test fields_agree(scope.rcwa_TE(args...,4),scope.fast_rcwa_TE(args...,4,4))
            @test fields_agree(scope.rcwa_TM(args...,4),scope.fast_rcwa_TM(args...,4,4))
        end
    end
    for order in (BACKENDS, reverse(BACKENDS))
        scope = Module(gensym(:Combined))
        for (_,file) in order
            load_backend!(scope,file)
        end
        Base.invokelatest() do
            first_backend = getfield(scope,first(order)[1])
            second_backend = getfield(scope,last(order)[1])
            for fn in (:rcwa_TE,:rcwa_TM,:fast_rcwa_TE,:fast_rcwa_TM,:rcwa_TE_grid,:rcwa_TM_grid,
                       :modes_TE,:modes_TM)
                @test getfield(scope,fn) === getfield(first_backend,fn)
                @test getfield(first_backend,fn) !== getfield(second_backend,fn)
            end
            for backend in (first_backend,second_backend)
                @test fields_agree(backend.rcwa_TE(args...,4),backend.fast_rcwa_TE(args...,4,4))
                @test fields_agree(backend.rcwa_TM(args...,4;factorization=:li),
                                   backend.fast_rcwa_TM(args...,4,4;factorization=:li))
            end
        end
    end
end
