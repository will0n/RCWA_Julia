# Shared checks for MKL, AppleAccelerate and CUDA grid implementations.
using Test, LinearAlgebra
include(joinpath(@__DIR__, "reference_rcwa.jl"))
include(joinpath(@__DIR__, "tm_reference.jl"))

function run_grid_checks(model; gpu=false)
    @testset "Period/depth grids against Float64 references" begin
        periods = Float32[1.1,1.25,1.4]
        depths = Float32[0,.19]
        f,nr,ng,n1,n2,wave = .37f0,1.65f0,1.1f0,1.3f0,1.2f0,.71f0
        orders = [1,-1,0,1]
        N,Nc = 4,2
        for incidence in (:littrow,.11f0,Float32[.11,-.08,.03]),
            factor in (:te,:li,:strict,:direct_p)
            fn = factor === :te ? model.rcwa_TE_grid : model.rcwa_TM_grid
            kw = factor === :te ? (;) : (;factorization=factor)
            r,t = fn(periods,depths,f,nr,ng,n1,n2,wave,N;
                     Nc,orders,incidence,batch_size=2,kw...)
            R,D = Array(r),Array(t)
            @test size(R) == size(D) == (3,2,4)
            @test R[:,:,1] == R[:,:,4] && D[:,:,1] == D[:,:,4]
            for i in eachindex(periods), j in eachindex(depths)
                theta = if incidence === :littrow
                    asin(Float64(wave)/(2*Float64(n1)*Float64(periods[i])))
                elseif incidence isa Real
                    Float64(incidence)
                else
                    Float64(incidence[i])
                end
                args = (Float64(periods[i]),Float64(f),Float64(depths[j]),
                        Float64(nr),Float64(ng),Float64(n1),Float64(n2),
                        Float64(wave),theta,N)
                rr,tt = factor === :te ? reference_rcwa(false,args;Nc) :
                                          tm_reference(args;Nc,factorization=factor)
                for (col,order) in enumerate(orders)
                    @test R[i,j,col] ≈ rr[order+Nc+1] rtol=7e-4 atol=3e-5
                    @test D[i,j,col] ≈ tt[order+Nc+1] rtol=7e-4 atol=3e-5
                end
            end
        end
        # One point and the default order selection.
        r,t = model.rcwa_TM_grid(periods[1:1],depths[1:1],f,nr,ng,n1,n2,wave,0;
                                 incidence=0f0)
        @test size(r) == size(t) == (1,1,1)
        @test isapprox(Array(r)[1]+Array(t)[1],1;atol=3e-5)
        # Workers are bounded by the Julia thread count on CPU.
        if !gpu
            a = model.rcwa_TE_grid(periods,depths,f,nr,ng,n1,n2,wave,N;
                                   Nc,incidence=.11f0,workers=min(2,Threads.nthreads()))
            b = model.rcwa_TE_grid(periods,depths,f,nr,ng,n1,n2,wave,N;
                                   Nc,incidence=.11f0)
            @test a[1] ≈ b[1] && a[2] ≈ b[2]
        end
        args = (periods,depths,f,nr,ng,n1,n2,wave,N)
        @test_throws ArgumentError model.rcwa_TE_grid(args...;Nc=5)
        @test_throws ArgumentError model.rcwa_TE_grid(args...;Nc,orders=[3])
        @test_throws ArgumentError model.rcwa_TE_grid(args...;workers=0)
        @test_throws ArgumentError model.rcwa_TE_grid(args...;batch_size=0)
        @test_throws DimensionMismatch model.rcwa_TE_grid(args...;incidence=Float32[.1])
        @test_throws ArgumentError model.rcwa_TM_grid(args...;factorization=:unknown)
        @test_throws ArgumentError model.rcwa_TE_grid(Float32[],args[2:end]...)
        @test_throws ArgumentError model.rcwa_TE_grid(periods,Float32[-1],args[3:end]...)
        @test_throws ArgumentError model.rcwa_TE_grid(Float32[.1],args[2:end]...;incidence=:littrow)
    end
    return nothing
end
