# Diagnose full eigenvectors before the physical field transform and crop.
function applcheck()
    io=csv("appl_eigen","pol,N,Nc,factor,method,version,relative_residual,orthogonality")
    for n in (15,40), c in (1,3,5,9,n), f in (:te,:li,:strict,:direct_p,:legacy),
        m in (:a64,:a32), (v,mod) in (("old",Old),("new",New))
        a=mod.RCWA_Appl
        T=typ(m)
        w=T(632.8); p=T(600); angle=asin(w/(2p)); b=T(1.457); d=2n+1; k=2c+1
        if f in (:te,:legacy)
            E=T.(a._tm_convolution(b^2,one(T),T(.5),d))
            K=Diagonal([sin(angle)-i*(w/p) for i in -n:n])
            if f==:te
                H=Matrix(K*K-E)
            else
                L=cholesky(Symmetric(E)).L
                P=T.(a._tm_convolution(inv(b^2),one(T),T(.5),d))
                H=Matrix(L'*(K*P*K-I)*L)
            end
            vals,U=a.ApplScalar._cpu_diffraction_modes(H,k)
        else
            s=a._tm_setup(p,T(.5),b,one(T),one(T),[w],[angle],n,c,:cpu,f,1)
            u,h=s.params[:,1]
            H=T[a._tm_entry(s.geom.coeff,i,j,u*u,u*h,h*h) for i in 1:d,j in 1:d]
            F=a._appl_modes!(copy(H),k,T==Float32 ? a._refinement(d,k) : nothing)
            vals,U=F.values,F.vectors
        end
        A=Float64.(Symmetric(H)); Q=Float64.(U)
        row(io,f==:te ? :TE : :TM,n,c,f,m,v,norm(A*Q-Q*Diagonal(Float64.(vals)))/norm(A),norm(Q'*Q-I))
    end
end
applcheck()
