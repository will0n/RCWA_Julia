# julia --project=apple --threads=auto benchmarks/metal_stages.jl [source_root]
using Metal, LinearAlgebra, Statistics
include(joinpath(isempty(ARGS) ? dirname(@__DIR__) : abspath(ARGS[1]),"rcwa_metal.jl"))
const M = RCWA_Metal
BLAS.set_num_threads(1)

function profile_grid()
    ps,ds = Float32.(604:4:1000),Float32.(304:4:700)
    wave,n1,n2 = 632.8f0,1f0,1.457f0
    angles = asin.(wave ./ (2 .* ps))
    pp,dd,aa = MtlArray.((ps,ds,angles))
    modes() = M.te_scan_modes(M.te_scan_matrices(1f0,.3f0,n2,1f0,n1,wave ./ ps,angles,15),15;backend=:jacobi)
    values,W = modes()
    k,B = 31,1024
    q = MtlArray{ComplexF32}(undef,k,B)
    x,y1,y2 = similar(q),similar(q),similar(q)
    nc = MtlArray{Float32}(undef,B)
    info = MtlArray{Int32}(undef,B)
    dr = MtlArray{Float32}(undef,k,B)
    dt = similar(dr)
    R = similar(dr,B,5)
    T = similar(R)
    ids = MtlArray(Int32.(14:18))
    factors() = @metal threads=128 groups=cld(k*B,128) M._metal_grid_factors!(
        q,x,y1,y2,nc,values,pp,dd,aa,wave,n1,n2,100,0,Val(false))
    function boundary()
        if isdefined(M,:_grid_eliminate!)
            @metal threads=320 groups=B M._metal_boundary!(
                dr,dt,info,nothing,W,W,q,x,y1,y2,nc,Val(true),100,0,Val(62))
        else
            @metal threads=64 groups=B M._metal_boundary!(
                dr,dt,info,nothing,W,W,q,x,y1,y2,nc,Val(true),100,0)
        end
    end
    gather() = @metal threads=128 groups=cld(5B,128) M._metal_grid_gather!(
        R,T,dr,dt,ids,B,0)
    println("stage,points,median_ms,p10_ms,p90_ms")
    for (name,fn,n) in (("modes",modes,100),("factors",factors,B),
                        ("boundary",boundary,B),("gather",gather,B))
        for _ in 1:3
            fn(); Metal.synchronize()
        end
        times = [(@elapsed begin fn(); Metal.synchronize() end)*1000 for _ in 1:15]
        println("$name,$n,$(median(times)),$(quantile(times,.1)),$(quantile(times,.9))")
    end
    @assert all(iszero,Array(info)) && all(isfinite,Array(R)) && all(isfinite,Array(T))
end
profile_grid()
