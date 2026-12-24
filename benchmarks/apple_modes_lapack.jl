using LinearAlgebra, Statistics
include("../rcwa_appl.jl")
include("../test/apple_mode_reference.jl")
BLAS.set_num_threads(1)
function trial(H,k,method)
    if method==:refine
        return RCWA_Appl.ApplScalar._cpu_diffraction_modes(Float32.(H),k)
    elseif method==:dc
        return LAPACK.syevd!('V','U',copy(H))
    elseif method==:paired
        v,U,_=RCWA_Appl.HostModes._ipt_te_modes(H,k+1)
        return v[1:k],U[:,1:k]
    else
        F=k==size(H,1) ? eigen!(Symmetric(copy(H))) : eigen!(Symmetric(copy(H)),1:k)
        return F.values,F.vectors
    end
end
open(joinpath(@__DIR__,"results_apple_standalone_modes","lapack.csv"),"w") do io
    println(io,"N,kind,k,method,median_us,qerr,residual,orth")
    for n in (15,40),kind in (:te,:li),k in (7,2n+1)
        a=Float32.((600,.5,1.457,1,1,1.457,632.8,asin(632.8/1200)))
        p,f,nr,ng,n1,_,w,t=Float64.(a)
        ref=physical_reference(a,-n,n,kind)
        H,_,_,_,R=RCWA_Appl.HostModes._tm_mode_operator(p,f,nr,ng,n1,w,t,-n:n,:li)
        kind==:te && (H=ref.A)
        for method in (:direct,:refine,:dc,:paired)
            method==:dc && k==7 && continue
            method==:paired && (kind!=:te || k!=7) && continue
            for _ in 1:3
                trial(H,k,method)
            end
            us=median([1e6*(@elapsed trial(H,k,method)) for _ in 1:31])
            v,U=trial(H,k,method)
            e=mode_errors(ref,sqrt.(complex.(-v)),kind==:te ? U : R'\Float64.(U))
            println(io,join((n,kind,k,method,us,e.qerr,e.residual,e.orth),","))
        end
    end
end
