# The geometry is read-only. Each task owns its eigensolver and boundary buffers.
function _appl_chunk!(R,Tout,points,p,d,n1,n2,waves,angles,N,Nc,geometry,::Val{TM},::Val{REFINE}) where {TM,REFINE}
    T = typeof(p)
    n,k = 2N+1,2Nc+1
    rows = N+1-Nc:N+1+Nc
    work = REFINE ? _refinement(n,k) : nothing
    H = Matrix{T}(undef,n,n)
    W = Matrix{T}(undef,k,k)
    EW = TM ? similar(W) : W
    A = Matrix{Complex{T}}(undef,2k,2k)
    rhs = Vector{Complex{T}}(undef,2k)
    x,y1,y2 = (Vector{Complex{T}}(undef,k) for _ in 1:3)
    for b in points
        λ,θ = waves[b],angles[b]
        a,h = n1*sin(θ),λ/p
        if TM
            # Evaluate the cancellation-prone polynomial in Float64 before
            # rounding to the requested eigensolver precision.
            u,v = geometry.params[1,b],geometry.params[2,b]
            @inbounds for j in 1:n, i in 1:j
                H[i,j] = _tm_entry(geometry.coeff,i,j,u*u,u*v,v*v)
            end
        else
            copyto!(H,geometry)
            @inbounds for i in 1:n
                H[i,i] += (a-(i-N-1)*h)^2
            end
        end
        F = _appl_modes!(H,k,work)
        if TM
            mul!(W,geometry.rotation,F.vectors)
            if geometry.li
                mul!(EW,geometry.field,W)
            else
                L = LowerTriangular(geometry.field)
                ldiv!(EW,L,W)
                ldiv!(L',EW)
            end
        else
            copyto!(W,view(F.vectors,rows,:))
        end
        nc = TM ? cos(θ)/n1 : n1*cos(θ)
        @inbounds for i in 1:k
            kx2 = (a-(i-Nc-1)*h)^2
            y1[i] = sqrt_m(n1^2-kx2)/(TM ? n1^2 : one(T))
            y2[i] = sqrt_m(n2^2-kx2)/(TM ? n2^2 : one(T))
        end
        @inbounds for j in 1:k
            q = sqrt(complex(F.values[j]))
            x[j] = exp(-T(2pi)*d/λ*q)
            for i in 1:k
                v = EW[i,j]*q
                c1,c2 = im*y1[i]*W[i,j],im*y2[i]*W[i,j]
                A[i,j],A[i,j+k] = c1+v,(c1-v)*x[j]
                A[i+k,j],A[i+k,j+k] = (c2-v)*x[j],c2+v
            end
        end
        fill!(rhs,0)
        rhs[Nc+1] = im*(nc+y1[Nc+1])
        ldiv!(lu!(A),rhs)
        @inbounds for i in 1:k
            r,t = zero(Complex{T}),zero(Complex{T})
            for j in 1:k
                r += W[i,j]*(rhs[j]+x[j]*rhs[j+k])
                t += W[i,j]*(x[j]*rhs[j]+rhs[j+k])
            end
            R[i,b] = abs2(r-(i==Nc+1))*real(y1[i])/nc
            Tout[i,b] = abs2(t)*real(y2[i])/nc
            isfinite(R[i,b]) && isfinite(Tout[i,b]) || error("nonfinite propagation at point $b")
        end
    end
end

function _appl_scan(p,f,d,nr,ng,n1,n2,waves,angles,N,Nc,workers,factorization,refine=true)
    Base.require_one_based_indexing(waves,angles)
    B = length(waves)
    B == length(angles) > 0 || throw(DimensionMismatch("expected paired nonempty scan vectors"))
    0 <= Nc <= N || throw(ArgumentError("expected 0 <= Nc <= N"))
    workers isa Integer && 1 <= workers <= Threads.nthreads() || throw(ArgumentError("invalid workers"))
    all(x->isfinite(x) && x>0,(p,nr,ng,n1,n2)) && isfinite(d) && 0 <= f <= 1 &&
        all(x->isfinite(x) && x>0,waves) && all(isfinite,angles) || throw(ArgumentError("invalid scan inputs"))
    N,Nc = Int(N),Int(Nc)
    T = typeof(p)
    tm = !isnothing(factorization)
    geometry = if tm
        (;geom,params,rows) = _tm_setup(p,f,nr,ng,n1,waves,angles,N,Nc,:cpu,factorization,workers)
        (;params,coeff=geom.coeff,rotation=T.(geom.S[rows,:]),field=T.(geom.field),li=factorization===:li)
    else
        -_tm_convolution(nr^2,ng^2,f,2N+1)
    end
    R = Matrix{Float64}(undef,2Nc+1,B)
    Tr = similar(R)
    args = (p,d,n1,n2,waves,angles,N,Nc,geometry,Val(tm),Val(T===Float32 && refine))
    if workers==1 || B==1
        _appl_chunk!(R,Tr,1:B,args...)
    else
        @sync for points in Iterators.partition(1:B,cld(B,workers))
            Threads.@spawn _appl_chunk!(R,Tr,points,args...)
        end
    end
    R,Tr
end

function fast_rcwa_TE(p::T,f::T,d::T,nr::T,ng::T,n1::T,n2::T,
                      w::AbstractVector{T},a::AbstractVector{T},N::Integer,Nc::Integer;
                      workers=1) where {T<:Union{Float32,Float64}}
    _appl_scan(p,f,d,nr,ng,n1,n2,w,a,N,Nc,workers,nothing)
end

function fast_rcwa_TM(p::T,f::T,d::T,nr::T,ng::T,n1::T,n2::T,
                      w::AbstractVector{T},a::AbstractVector{T},N::Integer,Nc::Integer;
                      workers=1,factorization=:li) where {T<:Union{Float32,Float64}}
    factorization isa Symbol || throw(ArgumentError("expected a TM factorization symbol"))
    _appl_scan(p,f,d,nr,ng,n1,n2,w,a,N,Nc,workers,factorization)
end

function fast_rcwa_TM(p::T,f::T,d::T,nr::T,ng::T,n1::T,n2::T,w::T,a::T,N::Integer,Nc::Integer;
                      factorization=:legacy) where {T<:AbstractFloat}
    factorization === :legacy && return ApplScalar.fast_rcwa_TM(p,f,d,nr,ng,n1,n2,w,a,N,Nc)
    map(vec,fast_rcwa_TM(p,f,d,nr,ng,n1,n2,[w],[a],N,Nc;factorization))
end

function rcwa_TM(p::T,f::T,d::T,nr::T,ng::T,n1::T,n2::T,w::T,a::T,N::Integer;
                 factorization=:legacy) where {T<:AbstractFloat}
    factorization === :legacy && return ApplScalar.rcwa_TM(p,f,d,nr,ng,n1,n2,w,a,N)
    fast_rcwa_TM(p,f,d,nr,ng,n1,n2,w,a,N,N;factorization)
end

rcwa_TE(p,f,d,nr,ng,n1,n2,w::AbstractVector,a::AbstractVector,N::Integer;kwargs...) =
    fast_rcwa_TE(p,f,d,nr,ng,n1,n2,w,a,N,N;kwargs...)
rcwa_TM(p,f,d,nr,ng,n1,n2,w::AbstractVector,a::AbstractVector,N::Integer;kwargs...) =
    fast_rcwa_TM(p,f,d,nr,ng,n1,n2,w,a,N,N;kwargs...)
