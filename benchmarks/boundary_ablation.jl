# julia --project=. --threads=1 benchmarks/boundary_ablation.jl
include("external_rcwa.jl")
include("ablation_toeplitz.jl")

function modal(a,tm)
    p,f,d,nr,ng,n1,n2,w,t,N = a
    m=2N+1
    E=RCWA_MKL._tm_convolution(nr^2,ng^2,f,m)
    k=n1*sin(t) .- (-N:N).*(w/p)
    if tm
        l,W,_,_,_=RCWA_MKL._cpu_tm_modes(p,f,nr,ng,n1,w,t,-N:N,1:m,:strict)
        U=E\W
    else
        l,W=eigen(Symmetric(Diagonal(k.^2)-E))
        U=W
    end
    q=sqrt.(complex.(l))
    adm(h)=RCWA_MKL.sqrt_m.(h^2 .- k.^2) ./ (tm ? h^2 : 1.)
    y,z=adm(n1),adm(n2)
    src=zeros(ComplexF64,m)
    src[N+1]=1
    (complex.(W),U.*transpose(q),exp.((-2pi*d/w).*q),im.*y,im.*z,src)
end

# The inactive polarization has a zero source, but participates in all solves.
function both(te,tm,istm)
    ntuple(6) do i
        i<=2 && return cat(tm[i],te[i];dims=(1,2))
        i==6 && return vcat(tm[i]*istm,te[i]*(!istm))
        vcat(tm[i],te[i])
    end
end

function direct(data; capture=false)
    W,V,x,y,z,s=data
    n=length(s)
    A,B=y.*W,z.*W
    H=[A+V (A-V).*transpose(x); (B-V).*transpose(x) B+V]
    rhs=[2 .*y.*s;zeros(ComplexF64,n)]
    capture && return H,rhs
    u=H\rhs
    b,a=view(u,1:n),view(u,n+1:2n)
    W*(b.+x.*a).-s,W*(x.*b.+a)
end

# Single-layer ETM recursion in the same scalar modal coordinates as direct().
function etm(data; capture=false)
    W,V,x,y,z,s=data
    n=length(s)
    F=[W W;V -V]
    J=Matrix{ComplexF64}(I,n,n)
    D=[J;-Diagonal(z)]
    U=F\D
    A,B=U[1:n,:],U[n+1:end,:]
    C=A/B
    G=F*[x.*C.*transpose(x);J]
    H=[-J; -Diagonal(y)]
    P=hcat(H,G)
    rhs=[s;-y.*s]
    u=P\rhs
    v=x.*view(u,n+1:2n)
    capture && return F,D,A,B,P,rhs,v
    u[1:n],B\v
end

function controls!(jobs,data,tag)
    F,D,A,B,P,rhs,v=etm(data;capture=true)
    H,b=direct(data;capture=true)
    buf,r=similar(H),similar(b)
    function reuse()
        copyto!(buf,H)
        copyto!(r,b)
        ldiv!(lu!(buf),r)
    end
    @assert isapprox(reuse(),H\b;rtol=1e-10)
    push!(jobs,"etm_"*tag=>(() -> etm(data)),
        "direct_"*tag=>(() -> direct(data)),
        "etm_solves_"*tag=>(() -> (F\D,A/B,P\rhs,B\v)),
        "direct_solve_"*tag=>(() -> H\b),
        "fresh_"*tag=>(() -> ldiv!(lu!(copy(H)),copy(b))),
        "reuse_"*tag=>reuse)
end

function vendor(a,tm)
    p,f,d,nr,ng,n1,n2,w,t,N=a
    top,bot=R.ConstantPerm(n1^2),R.ConstantPerm(n2^2)
    layer=R.PatternedLayer(d,[R.ConstantPerm(ng^2),R.ConstantPerm(nr^2)],[R.Rectangle(f,1.)])
    model=R.RCWAModel([layer],top,bot)
    g=R.rcwagrid(N,0,p,p,rad2deg(t),0.,w,top)
    src=R.rcwasource(g)[tm ? 2 : 1]
    modes=R.ETM.eigenmodes(g,w,model.layers)
    sup=R.ETM.halfspace(g.Kx,g.Ky,top,w)
    sub=R.ETM.halfspace(g.Kx,g.Ky,bot,w)
    () -> R.etm_reftra(src,model,g,w,modes,sup,sub)
end

function power(data,fields,idx)
    y,z=data[4:5]
    norm0=imag(sum(y.*data[6]))
    r,t=fields
    (sum(abs2.(r[idx]).*imag.(y[idx]))/norm0,sum(abs2.(t[idx]).*imag.(z[idx]))/norm0)
end

function run_ablation()
    BLAS.set_num_threads(1)
    rng=MersenneTwister(202612)
    out=mkpath(joinpath(@__DIR__,"results_external_rcwa"))
    open(joinpath(out,"boundary.csv"),"w") do io
        println(io,"p,N,angle,pol,method,median_ms,q25_ms,q75_ms,bytes,max_RT_delta")
        for (p,f) in ((600.,.5),(800.,.3)), N in (15,40), angle in (:littrow,:oblique), tm in (false,true)
            a=(p,f,500.,1.457,1.,1.,1.457,632.8,angle==:littrow ? asin(632.8/(2p)) : deg2rad(20.),N)
            te,mag=modal(a,false),modal(a,true)
            single=tm ? mag : te
            full=both(te,mag,tm)
            cached=vendor(a,tm)
            ref=cached()
            jobs=Pair{String,Function}[]
            push!(jobs,"etm_cached"=>cached,
                "etm_total"=>(() -> external(a,tm,false,R.etm_reftra)),
                "local_total"=>(() -> local_rt(a,tm,false,:strict,:cpu)))
            err=maximum(abs.(ref.-jobs[end].second()))
            for (data,tag) in ((single,"one"),(full,"both"))
                controls!(jobs,data,tag)
                x,y=direct(data),etm(data)
                @assert all(isapprox(r,t;atol=1e-9,rtol=1e-9) for (r,t) in zip(x,y))
                for fields in (x,y)
                    err=max(err,maximum(abs.(ref.-power(data,fields,:))))
                end
            end
            @assert err<1e-9
            append!(jobs,toe_jobs(a,tm))
            times=[Float64[] for j in jobs]
            for (_,fn) in jobs
                fn()
            end
            bytes=[@allocated(fn()) for (_,fn) in jobs]
            GC.gc(true)
            for _ in 1:11, j in randperm(rng,length(jobs))
                fn=jobs[j].second
                push!(times[j],1e3*(@elapsed fn()))
            end
            for (j,(name,_)) in enumerate(jobs)
                v=times[j]
                println(io,join((p,N,angle,tm ? "TM" : "TE",name,median(v),quantile(v,.25),quantile(v,.75),bytes[j],err),","))
            end
            flush(io)
        end
    end
end
run_ablation()
