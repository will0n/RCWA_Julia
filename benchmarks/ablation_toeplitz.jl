function toe_jobs(a,tm)
    p,f,d,nr,ng,n1,n2,w,t,N=a
    n=2N+1
    er,eg=nr^2,ng^2
    g=R.rcwagrid(N,0,p,p,rad2deg(t),0.,w,R.ConstantPerm(n1^2))
    geometry=R.Rectangle(f,1.)
    external_E()=complex(eg)*I+R.Common.reciprocal(geometry,g.dnx,g.dny)*complex(er-eg)
    coeff()=[er*f+eg*(1-f);[(er-eg)*sinc(f*i)*f for i in 1:n-1]]
    local_E()=tm ? RCWA_MKL._tm_convolution(er,eg,f,n) : Matrix(RCWA_MKL.SymmetricToeplitz(coeff()))
    dense()=[(i==j ? eg : 0.)+(er-eg)*sinc(f*(i-j))*f for i in 1:n,j in 1:n]
    c=zeros(n)
    C=zeros(n,n)
    function fill_E!(buf,out)
        @inbounds for i in 1:n
            buf[i]=(i==1 ? eg : 0.)+(er-eg)*sinc(f*(i-1))*f
        end
        @inbounds for j in 1:n,i in 1:n
            out[i,j]=buf[abs(i-j)+1]
        end
        out
    end
    jobs=Pair{String,Function}["toe_external"=>external_E,"toe_local"=>local_E,
        "toe_dense_real"=>dense,"toe_fresh"=>(() -> fill_E!(similar(c),similar(C))),
        "toe_cached"=>(() -> fill_E!(c,C))]
    ref=external_E()
    for (_,fn) in jobs
        @assert maximum(abs,fn()-ref)<1e-11
    end
    jobs
end
