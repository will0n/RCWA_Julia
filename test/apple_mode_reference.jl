using LinearAlgebra
function physical_reference(args,lo,hi,kind)
    p,f,nr,ng,n1,_,w,t=Float64.(args)
    orders=lo:hi
    C=[f*sinc(f*(i-j)) for i in orders,j in orders]
    E=(nr^2-ng^2)*C+ng^2*I
    P=(nr^-2-ng^-2)*C+ng^-2*I
    K=Diagonal(n1*sin(t) .- orders.*(w/p))
    B=K*(kind==:direct_p ? P*K : E\K)-I
    A=kind==:te ? K*K-E : kind==:li ? P\B : E*B
    F=eigen(Matrix(A);sortby=real)
    mu=real.(F.values)
    metric=kind==:te ? I : kind==:li ? P : inv(E)
    (;A,mu,q=sqrt.(complex.(-mu)),V=F.vectors,metric,weight=kind==:te ? I : P)
end

# At a split eigenvalue compare inclusion in the whole tied space.
function cluster_error(V,W,mu)
    i=1
    err=0.0
    while i<=size(W,2)
        j=i
        while j<length(mu) && mu[j+1]-mu[j]<=1e-5*max(1,abs(mu[j]))
            j+=1
        end
        if j>i
            U=Matrix(qr(V[:,i:j]).Q)
            X=Matrix(qr(W[:,i:min(j,end)]).Q)
            err=max(err,opnorm(X-U*(U'*X)))
        end
        i=j+1
    end
    err
end

function mode_errors(ref,q,W)
    q=ComplexF64.(Array(q))
    W=Float64.(Array(W))
    k=length(q)
    Y=ref.A*W
    R=Y+W*Diagonal(q.^2)
    G=W'*ref.metric*W
    d=sqrt.(diag(G))
    (;qerr=maximum(abs,q-ref.q[1:k]),muerr=maximum(abs,q.^2+ref.mu[1:k]),
      residual=norm(R)/norm(Y),column=maximum(j->norm(R[:,j])/norm(Y[:,j]),1:k),
      orth=norm(G./(d*d')-I),normal=maximum(abs,diag(W'*ref.weight*W).-1),
      cluster=cluster_error(ref.V,W,ref.mu))
end
