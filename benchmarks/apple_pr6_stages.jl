# Complete Metal-only repeat, with independent randomization and no CPU grids.
Random.seed!(rng,6121)
function repeat_grid()
    for (n,c) in configs, p in (:TE,:TM)
        empty!(jobs)
        for m in solvers(p,c)
            addpair(mod->grid(mod,m,p,n,c),m)
        end
        record("repeat,$p,$n,$c,$(factor(p))",11)
    end
end
function stages(mod,p,n,c,point,m)
    g=mod.RCWA_Metal
    ps=point ? [600f0] : Float32.(PS)
    ds=point ? [500f0] : Float32.(DS)
    angles=asin.(632.8f0 ./ (2 .* ps))
    f=point ? .5f0 : .3f0
    k=2c+1
    waves=fill(632.8f0,length(ps))
    B=point ? 1 : 1024
    if p==:TE
        A=g.te_scan_matrices(1f0,f,1.457f0,1f0,1f0,waves ./ ps,angles,n)
        solve=()->g.te_scan_modes(A,c;backend=m,workers=point ? 1 : W)
        l,U=solve()
        V=U
    else
        solve=()->g.tm_scan_modes(ps,f,1.457f0,1f0,1f0,waves,angles,n,c;
            backend=m,workers=point ? 1 : W,factorization=:li)
        l,U,V=solve()
    end
    modes=()->solve()
    if point
        propagate=()->g._propagate_scan(ps[1],ds[1],1f0,1.457f0,waves,angles,n,c,l,U,p==:TE ? nothing : V)
    else
        propagate=()->g._grid_propagate(ps,ds,1f0,1.457f0,632.8f0,angles,n,c,l,U,
                                       p==:TE ? nothing : V,collect(-2:2),1024)
    end
    pp,dd,aa=MtlArray.((ps,ds,angles))
    q=MtlArray{ComplexF32}(undef,k,B)
    x,y1,y2=similar(q),similar(q),similar(q)
    nc=MtlArray{Float32}(undef,B)
    info=MtlArray{Int32}(undef,B)
    dr=MtlArray{Float32}(undef,k,B);dt=similar(dr)
    factors() = @metal threads=128 groups=cld(k*B,128) g._metal_grid_factors!(
        q,x,y1,y2,nc,l,pp,dd,aa,632.8f0,1f0,1.457f0,length(ps),0,Val(p==:TM))
    cap=point || c<5 ? 0 : c==5 ? 22 : c<=9 ? 38 : 62
    nt=cap==0 ? min(128,32*cld(2k,32)) : cap==62 ? 320 : 128
    boundary() = @metal threads=nt groups=B g._metal_boundary!(
        dr,dt,info,nothing,U,V,q,x,y1,y2,nc,Val(true),length(ps),0,Val(cap))
    factors();boundary();Metal.synchronize()
    @assert all(iszero,Array(info))
    (;modes,propagate,factors,boundary)
end
function stagebench()
    for (n,c) in ((15,15),(40,3)), p in (:TE,:TM), point in (true,false)
        for m in solvers(p,c)
            pair=[stages(mod,p,n,c,point,m) for mod in (Old,New)]
            for part in (m==:jacobi ? (:modes,:propagate,:factors,:boundary) : (:modes,))
                empty!(jobs)
                for (v,group) in zip(("old","new"),pair)
                    push!(jobs,(String(m),v,true,getproperty(group,part)))
                end
                prefix=point ? "single" : "grid"
                record("$(prefix)_$part,$p,$n,$c,$(factor(p))",point ? 31 : 11)
            end
        end
    end
end
stagebench()
repeat_grid()
# Isolate the single-point CPU TE eigensolve and a dense boundary system
# with the same Float64 block assembly as the physical reference.
function cpuparts(mod,n,c,m)
    a=mod.RCWA_Appl.ApplScalar
    T=typ(m)
    w=T(632.8); b=T(1.457); f=T(.5); angle=asin(w/T(1200))
    coeff=[b^2*f+1-f;[(b^2-1)*sinc(j*f)*f for j in 1:2n]]
    x=sin(angle) .- T.(-n:n).*(w/T(600))
    H=Diagonal(x.^2)-[coeff[abs(i-j)+1] for i in 1:2n+1,j in 1:2n+1]
    modes=()->a._cpu_diffraction_modes(H,2c+1)
    vals,V=modes()
    Z=Float64.(V[n+1-c:n+1+c,:])
    q=sqrt.(complex.(Float64.(vals)))
    kx=Float64.(x[n+1-c:n+1+c])
    y(z)=im*Diagonal(conj.(sqrt.(complex.(z^2 .- kx.^2))))*Z
    A,B,C=y(1.),y(Float64(b)),Z*Diagonal(q)
    rhs=zeros(ComplexF64,4c+2); rhs[c+1]=2im*cos(angle)
    phase=()->Diagonal(exp.((-2pi*500/Float64(w)).*q))
    X=phase()
    system=[A+C (A-C)*X; (B-C)*X B+C]
    boundary=()->system \ rhs
    (;modes,phase,boundary)
end
for (n,c) in ((15,15),(40,3)), m in (:a64,:a32)
    pair=[cpuparts(mod,n,c,m) for mod in (Old,New)]
    for part in (:modes,:phase,:boundary)
        empty!(jobs)
        for (v,group) in zip(("old","new"),pair)
            push!(jobs,(String(m),v,false,getproperty(group,part)))
        end
        record("cpu_$part,TE,$n,$c,te",31)
    end
end
