include("../test/tm_reference.jl")
const ga = csv("grid_accuracy",keys6*",DR_old,DT_old,DR_ref,DT_ref,Rmin,Rmax,Tmin,Tmax,energy,total_R_error,total_T_error")
const go6 = csv("grid_orders","pol,N,Nc,method,order,DR_ref,DT_ref")
const trunc6 = csv("truncation","pol,N,Nc,modal_DR,modal_DT,fourier_DR,fourier_DT")
const eig6 = csv("eigen","pol,N,Nc,method,version,problems,accepted,fallback,relative_residual,orthogonality")
const why6 = csv("ipt_detail","N,Nc,accepted,zero_den,nonfinite,residual,overlap,gram,bound")
# Dense Float64 reference. Reuse only the depth-independent factors.
function refgrid(p,n,c,ps=PS,ds=DS)
    r=zeros(length(ps),length(ds),2c+1); t=similar(r)
    Threads.@threads for i in eachindex(ps)
        period=ps[i]; a=asin(632.8/(2period))
        kx=sin(a) .- (-n:n).*(632.8/period)
        rows=n+1-c:n+1+c
        k=2c+1
        if p==:TE
            e=[1.457^2*.3+.7;[(1.457^2-1)*.3*sinc(.3*j) for j in 1:2n]]
            H=Diagonal(kx.^2)-[e[abs(u-v)+1] for u in 1:2n+1,v in 1:2n+1]
            F=eigen(Symmetric(H))
            vals=F.values[1:k]; U=F.vectors[rows,1:k]; V=U
        else
            vals,U,V=tm_reference_modes((period,.3,0.,1.457,1.,1.,1.457,632.8,a,n);Nc=c)
        end
        q=sqrt.(complex.(vals))
        y(b)=conj.(sqrt.(complex.(b^2 .- kx[rows].^2))) ./ (p==:TE ? 1. : b^2)
        y1,y2=y(1.),y(1.457)
        A,B,C=im*Diagonal(y1)*U,im*Diagonal(y2)*U,V*Diagonal(q)
        rhs=zeros(ComplexF64,2k);rhs[c+1]=im*(cos(a)+y1[c+1])
        for j in eachindex(ds)
            X=Diagonal(exp.((-2pi*ds[j]/632.8).*q))
            sol=[A+C (A-C)*X; (B-C)*X B+C] \ rhs
            vr=[U U*X]*sol;vr[c+1]-=1
            vt=[U*X U]*sol
            r[i,j,:]=abs2.(vr).*real.(y1)./cos(a)
            t[i,j,:]=abs2.(vt).*real.(y2)./cos(a)
        end
    end
    r,t
end

# Diagnostic launch only. Keep L=0. DETAIL=true exposes the shared kernel's
# rejection priority without changing the production Metal solver.
function reasons(A,n,c,flags)
    M=New.RCWA_Metal.MetalEigen
    k=2c+1; h=max(7,k); d=2n+1
    vals=MtlArray{Float32}(undef,k,100)
    vecs=MtlArray{Float32}(undef,k,k,100)
    status=MtlArray(ones(Int32,100))
    scratch=d*d+2d*h+h*h+2d+5h+50+3*M.THREADS+64<=8192 ? nothing : similar(A)
    @metal threads=M.THREADS groups=100 M.ipt_kernel!(vals,vecs,status,A,Int32(n+1-c),
        Int32(12),Val(d),Val(h),scratch,Val(0),Val(true))
    codes=Array(status)
    @assert (codes.==0)==(flags.==0)
    row(why6,n,c,(count(==(v),codes) for v in (0,10,5,6,7,8,9))...)
end
function diagnostic(mod,v,p,n,c)
    g=mod.RCWA_Metal
    wave=632.8f0; ps=Float32.(PS); angles=asin.(wave ./ (2 .* ps))
    d=2n+1; k=2c+1
    if p==:TE
        A=g.te_scan_matrices(1f0,.3f0,1.457f0,1f0,1f0,wave ./ ps,angles,n)
    else
        setup=g._tm_setup(ps,.3f0,1.457f0,1f0,1f0,fill(wave,100),angles,n,c,:jacobi,:li,W)
        H=zeros(Float64,d,d,100)
        for b in 1:100
            a,h=setup.params[:,b]
            for j in 1:d,i in 1:d
                H[i,j,b]=g._tm_entry(setup.geom.coeff,i,j,a*a,a*h,h*h)
            end
        end
        A=MtlArray(Float32.(H))
    end
    mats=Float64.(Array(A))
    for m in solvers(p,c)
        if m==:cpu && p==:TM
            # TM on the host diagonalizes Float64 before rotating and rounding.
            eig=[k==d ? eigen(Symmetric(H[:,:,b])) : eigen(Symmetric(H[:,:,b]),1:k) for b in 1:100]
            l=hcat((z.values for z in eig)...)
            U=cat((z.vectors for z in eig)...;dims=3)
            flags=Int[]
        elseif m==:cpu
            l,U=g.CPUScan.cpu_scan(Array(A),k,1:d;workers=W)
            flags=Int[]
        else
            l,U,flags=g._metal_eigen(A,k,1:d;ipt=m==:ipt,return_status=true)
            if m==:ipt
                _,_,actual=g._metal_eigen(A,k,n+1-c:n+1+c;ipt=true,return_status=true)
                @assert flags==actual
                v=="new" && reasons(A,n,c,flags)
            end
        end
        L=Float64.(Array(l)); Q=Float64.(Array(U))
        residual=orth=0.
        for b in 1:100
            H0=p==:TM && m==:cpu ? H[:,:,b] : mats[:,:,b]; Z=Q[:,:,b]
            residual=max(residual,norm(H0*Z-Z*Diagonal(L[:,b]))/norm(H0))
            orth=max(orth,norm(Z'*Z-I))
        end
        row(eig6,p,n,c,m,v,100,m==:ipt ? count(iszero,flags) : "",
            m==:ipt ? count(==(1),flags) : "",residual,orth)
    end
end
host6(z)=map(x->Float64.(Array(x)),z)
delta6(a,b)=map((x,y)->maximum(abs,x-y),a,b)
function verify()
    ps=PS[1:11:end]; ds=DS[[1,50,100]]
    full=Dict((p,n)=>refgrid(p,n,n,ps,ds) for n in (10,15,25,40,60) for p in (:TE,:TM))
    for (n,c) in configs,p in (:TE,:TM)
        println("verify $n $c $p");flush(stdout)
        ref=refgrid(p,n,c)
        cropped(d)=map(x->x[:,:,d+1-c:d+1+c],full[p,d])
        row(trunc6,p,n,c,delta6(map(x->x[1:11:end,[1,50,100],:],ref),cropped(n))...,
             delta6(cropped(n),cropped(60))...)
        for (v,mod) in (("old",Old),("new",New))
            diagnostic(mod,v,p,n,c)
        end
        for m in (:a1,:amt,solvers(p,c)...)
            old=host6(grid(Old,m,p,n,c;allrows=true)())
            new=host6(grid(New,m,p,n,c;allrows=true)())
            @assert all(x->size(x)==(100,100,2c+1) && all(isfinite,x),new)
            for (v,z) in (("old",old),("new",new))
                R,T=map(x->sum(x;dims=3),z)
                totals=map(x->sum(x;dims=3),ref)
                row(ga,"grid",p,n,c,factor(p),m,v,delta6(z,old)...,delta6(z,ref)...,
                    extrema(R)...,extrema(T)...,maximum(abs,R+T .- 1),delta6((R,T),totals)...)
            end
            for o in -c:c
                row(go6,p,n,c,m,o,(maximum(abs,x[:,:,o+c+1]-y[:,:,o+c+1]) for (x,y) in zip(new,ref))...)
            end
            if gpu(m)
                @assert host6(grid(New,m,p,n,c;batch=777)())==map(x->x[:,:,c-1:c+3],new)
            end
        end
        foreach(flush,files)
    end
end
verify()
