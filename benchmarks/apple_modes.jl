# julia --project=apple benchmarks/apple_modes.jl
# Separate assembly rounding from the eigensolver error on the same rounded H.
using Printf, LinearAlgebra
include("../rcwa_appl.jl")

function diagnose(pol,N,Nc)
    n,k = 2N+1,2Nc+1
    p,f,nr,ng,n1 = 1f0,.37f0,1.65f0,1.1f0,1f0
    θ = .11f0
    geom = RCWA_Appl._tm_geometry(f,nr,ng,N,k,:li)
    work = RCWA_Appl._refinement(n,k)
    maxima = zeros(4)
    for λ in range(.68f0,.74f0;length=128)
        function matrix(T)
            if pol === :TE
                a,h = T(n1)*sin(T(θ)),T(λ)/T(p)
                H = -RCWA_Appl._tm_convolution(T(nr)^2,T(ng)^2,T(f),n)
                for i in 1:n
                    H[i,i] += (a-(i-N-1)*h)^2
                end
                return H
            end
            a,h = n1*sin(Float64(θ)),Float64(λ)/p
            [T(RCWA_Appl._tm_entry(geom.coeff,i,j,a*a,a*h,h*h)) for i in 1:n,j in 1:n]
        end
        A,H = matrix(Float64),matrix(Float32)
        ref = eigvals(Symmetric(A),1:7)
        rounded = eigvals(Symmetric(Float64.(H)),1:7)
        old = RCWA_Appl._appl_modes!(copy(H),k,nothing)
        new = RCWA_Appl._appl_modes!(H,k,work)
        maxima .= max.(maxima,(opnorm(A,Inf),maximum(abs,ref-rounded),
                              maximum(abs,old.values[1:7]-rounded),
                              maximum(abs,new.values[1:7]-rounded)))
    end
    @printf("%s %2d %10.3f %12.4e %12.4e %12.4e\n",pol,N,maxima...)
end
println("pol N  max_norm_inf  assembly_q2  old_solve_q2 new_solve_q2")
for pol in (:TE,:TM), N in (8,20,40)
    diagnose(pol,N,5)
end
