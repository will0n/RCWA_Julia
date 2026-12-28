using Test, LinearAlgebra
if only(ARGS)=="deps-first"
    using AppleAccelerate, Metal, SimpleRCWA1D
else
    using SimpleRCWA1D
    @test_throws ArgumentError backend(:apple)
    @test_throws ArgumentError RCWA_Metal.rcwa_TE()
    using AppleAccelerate
    @test_throws ArgumentError backend(:metal)
    using Metal
end
using SimpleRCWA1D, AppleAccelerate, Metal
BLAS.set_num_threads(1)
const A=RCWA_Appl
const G=RCWA_Metal
@testset "Apple package and device placement" begin
    @test pkgversion(SimpleRCWA1D)==v"1.2.1"
    @test backend(:cpu)===SimpleRCWA1D
    @test backend(:metal)===G._solver()
    @test backend(:apple)===A._solver()
    @test_throws ArgumentError backend(:cuda)
    @test_throws ArgumentError backend(:mkl)
    for (ns,key,T) in ((A,:apple,Float64),(G,:metal,Float32))
        direct=backend(key)
        @test all(n->isdefined(ns,n),filter(!=(nameof(direct)),names(direct)))
        p,f,d,r,g,n1,n2,w,t=T.((600,.5,500,1.457,1,1,1.457,632.8,asin(632.8/1200)))
        a=(p,f,d,r,g,n1,n2,w,t)
        scan=(p,f,d,r,g,n1,n2,[w,w],[t,t],15,3)
        for pol in (:TE,:TM)
            kw=pol==:TE ? (;) : (;factorization=:li)
            for (name,args,dims) in ((Symbol(:rcwa_,pol),(a...,15),(31,)),
                                     (Symbol(:fast_rcwa_,pol),(a...,15,3),(7,)),
                                     (Symbol(:fast_rcwa_,pol),scan,(7,2)),
                                     (Symbol(:rcwa_,pol,:_grid),([p,p],[d,d],f,r,g,n1,n2,w,15),(2,2,31)))
                result=getfield(ns,name)(args...;kw...)
                ref=getfield(direct,name)(args...;kw...)
                @test all(x->size(x)==dims && (ns===G ? x isa MtlArray{Float32} : x isa Array{Float64}),result)
                @test map(Array,result)==map(Array,ref)
            end
            modes=getfield(ns,Symbol(:modes_,pol))
            for solver in (ns===G ? (:cpu,:auto,:jacobi) : (:cpu,:auto))
                q,W=modes(p,f,r,g,n1,n2,w,t,-15,15;nmodes=7,eigensolver=solver,kw...)
                @test size(q)==(7,) && size(W)==(31,7)
                @test eltype(q)==Complex{T} && eltype(W)==T
                @test solver===:jacobi ? q isa MtlArray && W isa MtlArray : q isa Array && W isa Array
            end
        end
        @test ns.sqrt_m(T(4))==2
        @test ns.xcorr_centered(T[1],T[1],0,0)==T[1]
    end
    p,f,d,r,g,n1,n2=600f0,.5f0,500f0,1.457f0,1f0,1f0,1.457f0
    w,t=Float32[630,632.8],Float32[.1,.2]
    args=(p,f,d,r,g,n1,n2,w,t,15,3)
    H=G.te_scan_matrices(p,f,r,g,n1,w,t,15)
    @test H isa MtlArray{Float32,3}
    vals,W=G.te_scan_modes(H,3;backend=:jacobi)
    @test vals isa MtlArray && W isa MtlArray
    tm=G.tm_scan_modes(p,f,r,g,n1,w,t,15,3;backend=:jacobi)
    @test all(x->x isa MtlArray,tm)
    cached=G.propagate_te_scan(args...,vals,W)
    @test map(Array,cached)==map(Array,G.fast_rcwa_TE_scan(args...;backend=:jacobi))
    @test all(x->x isa MtlArray{Float32,2},G.fast_rcwa_TM_scan(args...;backend=:jacobi))
    @test_throws ArgumentError G.rcwa_TE_grid([p],[d],f,r,g,n1,n2,w[1],15;eigensolver=:auto)
    @test_throws ArgumentError G.rcwa_TM_grid([p],[d],f,r,g,n1,n2,w[1],15;eigensolver=:auto)
    Metal.synchronize()
end
