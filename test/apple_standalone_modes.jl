using Test, Metal
include("../rcwa_appl.jl")
include("../rcwa_metal.jl")
include("apple_mode_reference.jl")
BLAS.set_num_threads(1)
const AP=RCWA_Appl
const MT=RCWA_Metal
const lit=asin(632.8/1200)
params(t=lit,r=1.457)=(600.,.5,r,1.,1.,1.457,632.8,t)
function check(api,a,l,h,k,kind,s)
    T=eltype(a)
    fn=kind==:te ? api.modes_TE : api.modes_TM
    kw=kind==:te ? (;) : (;factorization=kind)
    q,W=fn(a...,Int32(l),Int64(h);nmodes=Int32(k),eigensolver=s,kw...)
    @test size(q)==(k,) && size(W)==(h-l+1,k)
    @test eltype(q)==Complex{T} && eltype(W)==T
    gpu=api===MT && s in (:ipt,:jacobi)
    @test (q isa MtlArray)==gpu && (W isa MtlArray)==gpu
    @test all(x->real(x)>=0 && imag(x)>=0,Array(q))
    e=mode_errors(physical_reference(a,l,h,kind),q,W)
    tol=T==Float32 ? 5e-4 : 2e-9
    @test e.residual<tol
    @test e.muerr<10tol
    @test e.orth<10tol
    @test e.normal<10tol
    @test e.cluster<10tol
end
@testset "Standalone Apple modes" begin
    for api in (AP,MT), T in (Float32,Float64)
        a=T.(params())
        for fn in (api.modes_TE,api.modes_TM)
            q,W=fn(a...,-40,40)
            @test size(W)==(81,81)
            @test_throws ArgumentError fn(a...,4,1)
            @test_throws ArgumentError fn(a...,1,4;nmodes=5)
            @test_throws ArgumentError fn(a...,1,4;nmodes=0)
            @test_throws ArgumentError fn(a...,1,4;eigensolver=:bad)
            @test_throws ArgumentError fn(T.(params(Inf))...,-4,4)
        end
        @test api.modes_TM(a...,-4,4)[1]≈api.modes_TM(a...,-4,4;factorization=:li)[1]
        @test_throws ArgumentError api.modes_TM(a...,-4,4;factorization=:bad)
        @test_throws ArgumentError api.modes_TM(a...,-4,4;eigensolver=:ipt)
        for kind in (:te,:li,:strict,:direct_p)
            check(api,a,-41,41,4,kind,:auto)
            check(api,a,-6,9,6,kind,:cpu)
        end
    end
    for (t,r) in ((lit,1.457),(-lit,1.457),(0.,1.),(0.,1.000001),(deg2rad(20.),3.4))
        a=Float32.(params(t,r))
        for kind in (:te,:strict,:direct_p,:li)
            check(MT,a,-7,8,6,kind,:jacobi)
            check(MT,a,-15,15,31,kind,:jacobi)
        end
        check(AP,params(t,r),-15,15,7,:te,:ipt)
        check(MT,a,-15,15,6,:te,:ipt)
    end
    a=Float32.(params())
    for k in (7,19,81), kind in (:te,:li,:strict,:direct_p)
        check(MT,a,-40,40,k,kind,:jacobi)
        kind==:te && k<=19 && check(MT,a,-40,40,k,kind,:ipt)
    end
    for k in (1,2,3,4,5)
        check(MT,a,-2,2,k,:te,:ipt)
    end
    for kind in (:te,:li,:strict,:direct_p)
        check(MT,a,0,0,1,kind,:jacobi)
        check(MT,a,-39,40,8,kind,:jacobi)
        check(AP,params(),-40,40,81,kind,:cpu)
        check(AP,a,-40,40,81,kind,:cpu)
    end
    for angle in (lit,-lit), k in (1,3,7)
        check(AP,Float32.(params(angle)),-40,40,k,:te,:ipt)
    end
    for i in (0,12)
        q,W,flag,stats=MT.modes_TE(a...,-40,40;nmodes=7,eigensolver=:ipt,
            maxiter=i,return_status=true,return_stats=true)
        @test flag==[Int32(i==0)]
        @test stats.counts==Dict((i==0 ? :disabled : :accepted)=>1)
        @test mode_errors(physical_reference(a,-40,40,:te),q,W).residual<5e-4
    end
    @test_throws ArgumentError MT.modes_TE(params()...,-10,10;eigensolver=:jacobi)
    @test_throws ArgumentError MT.modes_TE(a...,-41,41;eigensolver=:jacobi)
    @test_throws ArgumentError MT.modes_TE(a...,-40,40;eigensolver=:ipt)
    @test_throws ArgumentError MT.modes_TE(a...,-7,8;eigensolver=:ipt,nmodes=3)
end
