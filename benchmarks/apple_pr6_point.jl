include("../test/reference_rcwa.jl")
include("../test/tm_reference.jl")
# Historical transformed-basis reference from test/cpu_solver.jl.
function historical_fast_tm_reference(args,nc)
    p,f,d,nr,ng,n1,n2,wave,theta = Float64.(args[1:9])
    N = Int(args[10]); n = 2N+1; k = 2nc+1
    function toe(a,b)
        c = [a*f+b*(1-f); [(a-b)*sinc(f*i)*f for i in 1:2N]]
        [c[abs(i-j)+1] for i in 1:n, j in 1:n]
    end
    E,P = toe(nr^2,ng^2),toe(inv(nr^2),inv(ng^2))
    F = cholesky(Symmetric(E))
    L,U = Matrix(F.L),Matrix(F.U)
    K = Diagonal(n1*sin(theta) .- collect(-N:N)*(wave/p))
    H = U*(K*P*K-I)*L
    modes = eigen(Symmetric(H),1:k)
    rows = (N+1-nc):(N+1+nc)
    W0 = modes.vectors[rows,:]
    W = LowerTriangular(L[1:k,1:k])*W0
    q = sqrt.(complex.(modes.values))
    V = (UpperTriangular(U[1:k,1:k])\W0)*Diagonal(q)
    X = Diagonal(exp.(-2pi/wave*d .* q))
    kx = diag(K)[rows]
    outgoing(x) = x >= 0 ? complex(sqrt(x)) : -sqrt(complex(x))
    y1 = outgoing.(n1^2 .- kx.^2)./n1^2
    y2 = outgoing.(n2^2 .- kx.^2)./n2^2
    a,b = im*Diagonal(y1)*W, im*Diagonal(y2)*W
    system = [a+V (a-V)*X; (b-V)*X b+V]
    rhs = zeros(ComplexF64,2k)
    rhs[nc+1] = im*(cos(theta)/n1+y1[nc+1])
    solution = system\rhs
    incident = zeros(ComplexF64,k); incident[nc+1] = 1
    vt = [W*X W]*solution
    vr = [W W*X]*solution-incident
    return abs2.(vr).*real.(y1.*(n1/cos(theta))),
           abs2.(vt).*real.(y2.*(n1/cos(theta)))
end
const acc = csv("point_accuracy",keys6*",DR_old,DT_old,DR_ref,DT_ref,R,T,energy,modal_DR,modal_DT,fourier_DR,fourier_DT")
const orders6 = csv("point_orders","case,pol,N,Nc,factor,method,order,DR_ref_error,DT_ref_error")
const ip = csv("point_ipt","case,N,Nc,version,accepted,jacobi")
function args6(T,n,kind)
    a = kind==:littrow ? asin(T(632.8)/(2T(600))) :
        T(deg2rad(get(Dict(:normal=>0,:angle10=>10,:angle20=>20,:angle35=>35),kind,10)))
    nr = kind==:weak ? 1.0001 : kind==:uniform ? 1.0 : 1.457
    (T.((600,.5,kind==:zero ? 0 : 500,nr,1,1,1.457,632.8))...,a,n)
end
function point(mod,m,p,n,c,f,kind,full)
    a = args6(typ(m),n,kind)
    fn = getfield(api(mod,m),Symbol(full ? "rcwa_" : "fast_rcwa_",p))
    args = full ? a : (a...,c)
    opts = gpu(m) && m!=:cpu ? (;eigensolver=m,kw(f)...) : kw(f)
    ()->fn(args...;opts...)
end
const cache6 = Dict{Any,Tuple{Vector{Float64},Vector{Float64}}}()
reference(a,c,f) = get!(()->compute_ref(a,c,f),cache6,(a,c,f))
function compute_ref(a,c,f)
    f==:te && return reference_rcwa(false,a;Nc=c)
    f==:legacy && return historical_fast_tm_reference(a,c)
    tm_reference(a;Nc=c,factorization=f)
end
function points()
    for kind in (:littrow,:normal,:angle10,:angle20,:angle35,:weak,:zero,:uniform),
        n in (15,40), c in (1,3,5,9,n), full in (c==n ? (false,true) : (false,)),
        f in (:te,:li,:strict,:direct_p,:legacy)
        p = f==:te ? :TE : :TM
        key = "$(kind)_$(full ? "full" : "fast"),$p,$n,$c,$f"
        empty!(jobs)
        for m in (:a64,:a32,solvers(p,c)...)
            f==:legacy && gpu(m) && continue
            addpair(mod->point(mod,m,p,n,c,f,kind,full),m)
        end
        kind==:littrow && record(key,31)
        for j in 1:2:length(jobs)
            name,_,_,fn = jobs[j]
            a = args6(typ(Symbol(name)),n,kind)
            ref = reference(a,c,f)
            zoom(x) = x[n+1-c:n+1+c]
            modal = zoom.(reference(a,n,f))
            hi = reference((a[1:9]...,80),80,f)
            fourier = map(x->x[81-c:81+c],hi)
            host(fn) = map(x->Float64.(Array(x)),fn())
            old = host(fn)
            for (v,out) in (("old",old),("new",host(jobs[j+1][4])))
                r,t = out
                @assert all(isfinite,r) && all(isfinite,t)
                err(x,y) = map((u,w)->maximum(abs,u-w),x,y)
                row(acc,key,name,v,err(out,old)...,err(out,ref)...,sum(r),sum(t),
                    abs(sum(r)+sum(t)-1),err(ref,modal)...,err(modal,fourier)...)
                if v=="new"
                    for l in -c:c
                        i=l+c+1
                        row(orders6,key,name,l,r[i]-ref[1][i],t[i]-ref[2][i])
                    end
                end
                if name=="ipt"
                    g = v=="old" ? Old.RCWA_Metal : New.RCWA_Metal
                    A = g.te_scan_matrices(a[1],a[2],a[4],a[5],a[6],[a[8]],[a[9]],n)
                    _,_,flags = g._metal_eigen(A,2c+1,n+1-c:n+1+c;ipt=true,return_status=true)
                    row(ip,kind,n,c,v,count(iszero,flags),count(==(1),flags))
                end
            end
        end
    end
end
points()
