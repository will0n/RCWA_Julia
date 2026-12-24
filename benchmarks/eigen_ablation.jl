# julia --project=. --threads=1 benchmarks/eigen_ablation.jl
include("external_rcwa.jl")

# At zero azimuth, reconstruct the two blocks of the patterned-layer operator.
function operators(a,tm)
    p,f,d,nr,ng,n1,n2,w,t,N = a
    g = R.rcwagrid(N,0,p,p,rad2deg(t),0.,w,R.ConstantPerm(n1^2))
    @assert iszero(g.Ky)
    E = complex(ng^2)*I + R.Common.reciprocal(R.Rectangle(f,1.),g.dnx,g.dny)*(complex(nr^2)-complex(ng^2))
    K = g.Kx
    TE = K.^2-E
    TM = K*(E\(K*E))-E
    L = cholesky(Symmetric(real(E))).L
    Z = L \ (real(K)*Matrix(L))
    H = Matrix(Symmetric(Z'*Z-L'*L))
    @assert iszero(imag(TM)) && iszero(imag(TE)) && ishermitian(TE)
    both(x,y) = cat(x,y;dims=(1,2))
    G = (both(TM,TE),tm ? TM : TE)
    S = (both(H,real(TE)),tm ? H : real(TE))
    for j in 1:2
        vals = eigvals(G[j])
        @assert maximum(abs,imag(vals)) < 1e-9
        @assert maximum(abs,sort(real(vals))-eigvals(Symmetric(S[j]))) < 1e-9
    end
    G,S
end

# Force all general cases through GEEV even when Julia detects Hermitian TE.
general(A) = LinearAlgebra.LAPACK.geev!('N','V',copy(A))
structured(A) = eigen(Hermitian(A))
function bench()
    BLAS.set_num_threads(1)
    rng = MersenneTwister(2026)
    out = mkpath(joinpath(@__DIR__,"results_external_rcwa"))
    open(joinpath(out,"ablation.csv"),"w") do io
        println(io,"p,N,angle,pol,method,median_ms,q25_ms,q75_ms")
        for (p,f) in ((600.,.5),(800.,.3)), N in (15,40), angle in (:littrow,:oblique), tm in (false,true)
            a = (p,f,500.,1.457,1.,1.,1.457,632.8,angle==:littrow ? asin(632.8/(2p)) : deg2rad(20.),N)
            G,S = operators(a,tm)
            jobs = Pair{String,Function}[]
            for mask in 0:7
                j = 1+(mask&1)
                M = mask&4==0 ? G[j] : S[j]
                A = mask&2==0 ? complex.(M) : real.(M)
                op = mask&4==0 ? general : structured
                push!(jobs,string(mask)=>(() -> op(A)))
            end
            push!(jobs,"native_full"=>(() -> eigen(G[1])),
                       "native_one"=>(() -> eigen(G[2])),
                       "etm"=>(() -> external(a,tm,false,R.etm_reftra)),
                       "local"=>(() -> local_rt(a,tm,false,:strict,:cpu)))
            for (_,fn) in jobs
                fn()
            end
            @assert maximum(abs.(jobs[end-1].second().-jobs[end].second())) < 1e-10
            times = [Float64[] for j in jobs]
            GC.gc(true)
            for _ in 1:11, j in randperm(rng,length(jobs))
                fn=jobs[j].second
                push!(times[j],1e3*(@elapsed fn()))
            end
            for (j,(name,_)) in enumerate(jobs)
                v=times[j]
                println(io,join((p,N,angle,tm ? "TM" : "TE",name,median(v),quantile(v,.25),quantile(v,.75)),","))
            end
            flush(io)
        end
    end
end
bench()
