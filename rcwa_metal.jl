using LinearAlgebra
using ToeplitzMatrices: SymmetricToeplitz
using AppleAccelerate
using Metal

const _TM_MODE_DEFAULT = :strict
Base.include(@__MODULE__, joinpath(@__DIR__, "common/cpu_modes.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "common/tm_geometry.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "experimental/cpu_scan.jl"))

@inline sqrt_m(x::Float32) = x >= 0 ? ComplexF32(sqrt(x),0) : ComplexF32(-0f0,-sqrt(-x))

function _check_scan(waves,angles,N,Nc,workers=1)
    length(waves) == length(angles) > 0 ||
        throw(DimensionMismatch("scan vectors must have equal positive length"))
    0 <= Nc <= N || throw(ArgumentError("expected 0 <= Nc <= N"))
    workers isa Integer && 1 <= workers <= Threads.nthreads() ||
        throw(ArgumentError("workers must be between 1 and Threads.nthreads()"))
end

Base.include(@__MODULE__, joinpath(@__DIR__, "apple/propagation.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "apple/eigen.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "common", "device_grid.jl"))

function _metal_te_matrix!(A,coeff,params)
    z = Int(thread_position_in_grid_1d())
    if z <= length(A)
        n = size(A,1)
        i,j,b = (z-1)%n+1,((z-1)÷n)%n+1,(z-1)÷(n*n)+1
        @inbounds begin
            a = -coeff[abs(i-j)+1]
            if i == j
                kx = muladd(Float32(n÷2+1-i),params[2,b],params[1,b])
                a += kx*kx
            end
            A[z] = a
        end
    end
    return
end

function te_scan_matrices(p,f,nr,ng,n1,waves,angles,N::Integer)
    _check_scan(waves,angles,N,0)
    Base.require_one_based_indexing(waves,angles)
    n = 2Int(N)+1
    coeff = [nr^2*f+ng^2*(1-f); [(nr^2-ng^2)*sinc(f*i)*f for i in 1:n-1]]
    params = Matrix{Float32}(undef,2,length(waves))
    for b in 1:length(waves)
        params[1,b] = n1*sin(angles[b])
        params[2,b] = waves[b]/p
    end
    A = MtlArray{Float32}(undef,n,n,length(waves))
    @metal threads=128 groups=cld(length(A),128) _metal_te_matrix!(
        A,_device(coeff),_device(params))
    return A
end

function te_scan_modes(A::MtlArray{Float32,3},Nc::Integer;backend=:cpu,workers=1)
    n,m,batch = size(A)
    n == m && isodd(n) && batch > 0 || throw(DimensionMismatch("expected odd square matrices"))
    0 <= Nc <= n÷2 || throw(ArgumentError("invalid truncation"))
    k,center = 2Int(Nc)+1,n÷2+1
    rows = (center-Nc):(center+Nc)
    if backend === :cpu
        return map(_device,CPUScan.cpu_scan(Array(A),k,rows;workers))
    elseif backend === :jacobi || backend === :ipt
        return _metal_eigen(A,k,rows;ipt=backend === :ipt)
    end
    throw(ArgumentError("unknown TE eigensolver $backend"))
end

"Paired TE scan. Supply (q², W) as modes to reuse the eigensolve across depths."
function fast_rcwa_TE_scan(p,f,d,nr,ng,n1,n2,waves,angles,N::Integer,Nc::Integer;
                           backend=:cpu,workers=1,modes=nothing)
    _check_scan(waves,angles,N,Nc,workers)
    if isnothing(modes)
        A = te_scan_matrices(p,f,nr,ng,n1,waves,angles,N)
        modes = te_scan_modes(A,Nc;backend,workers)
    end
    return propagate_te_scan(p,f,d,nr,ng,n1,n2,waves,angles,N,Nc,modes...)
end

function fast_rcwa_TE(p::Float32,f::Float32,d::Float32,nr::Float32,ng::Float32,
                      n1::Float32,n2::Float32,waves::AbstractVector{Float32},
                      angles::AbstractVector{Float32},N::Integer,Nc::Integer;
                      eigensolver=:cpu,kwargs...)
    fast_rcwa_TE_scan(p,f,d,nr,ng,n1,n2,waves,angles,N,Nc;backend=eigensolver,kwargs...)
end

function fast_rcwa_TE(p::Float32,f::Float32,d::Float32,nr::Float32,ng::Float32,
                      n1::Float32,n2::Float32,wave::Float32,angle::Float32,
                      N::Integer,Nc::Integer;eigensolver=:cpu,modes=nothing,workers=1)
    waves,angles = [wave],[angle]
    _check_scan(waves,angles,N,Nc,workers)
    k = 2Int(Nc)+1
    if isnothing(modes) && !(eigensolver isa Symbol)
        A = te_scan_matrices(p,f,nr,ng,n1,waves,angles,N)
        modes = eigensolver(reshape(A,2N+1,2N+1),k,(N+1-Nc):(N+1+Nc))
    end
    if !isnothing(modes)
        length(modes[1]) == k && size(modes[2]) == (k,k) ||
            throw(DimensionMismatch("invalid single-point TE modes"))
        modes = reshape(modes[1],k,1),reshape(modes[2],k,k,1)
    end
    r,t = fast_rcwa_TE_scan(p,f,d,nr,ng,n1,n2,waves,angles,N,Nc;
                            backend=eigensolver,modes,workers)
    return vec(r),vec(t)
end

# Apply P or solve L*L'*EW=W for all columns, without a GPU matrix inverse.
function _metal_tm_field!(EW,field,W,::Val{LI}) where LI
    z = Int(thread_position_in_grid_1d())
    k = size(W,1)
    if LI
        if z <= length(W)
            i,j = (z-1)%k+1,(z-1)÷k+1
            v = 0f0
            @inbounds for l in 1:k
                v = muladd(field[i,l],W[l,j],v)
            end
            @inbounds EW[z] = v
        end
    elseif z <= length(W)÷k
        @inbounds for i in 1:k
            v = W[i,z]
            for l in 1:i-1
                v -= field[i,l]*EW[l,z]
            end
            EW[i,z] = v/field[i,i]
        end
        @inbounds for i in k:-1:1
            v = EW[i,z]
            for l in i+1:k
                v -= field[l,i]*EW[l,z]
            end
            EW[i,z] = v/field[i,i]
        end
    end
    return
end

"Return (q², W, EW) on Metal, with physical Fourier rows selected after rotation."
function tm_scan_modes(p,f,nr,ng,n1,waves,angles,N::Integer,Nc::Integer;
                       backend=:cpu,factorization=:li,workers=1)
    (;geom,params,rows,n,k,batch) = _tm_setup(p,f,nr,ng,n1,waves,angles,N,Nc,
                                             backend,factorization,workers)
    vals,W = if backend === :cpu
        map(_device,_tm_cpu_modes(geom,params,rows,Int(workers)))
    else
        # Metal has no Float64 arithmetic. Round only after the cancellation
        # in the quadratic expansion, then diagonalize the batch on device.
        H = Array{Float32}(undef,n,n,batch)
        @inbounds for b in 1:batch
            a,h = params[1,b],params[2,b]
            for j in 1:n, i in 1:j
                H[i,j,b] = H[j,i,b] = Float32(_tm_entry(geom.coeff,i,j,a*a,a*h,h*h))
            end
        end
        _metal_eigen(_device(H),k,rows;transform=_device(geom.S))
    end
    EW = similar(W)
    li = factorization === :li
    count = li ? length(W) : k*batch
    @metal threads=128 groups=cld(count,128) _metal_tm_field!(
        reshape(EW,k,:),_device(geom.field),reshape(W,k,:),Val(li))
    return vals,W,EW
end

function fast_rcwa_TM_scan(p,f,d,nr,ng,n1,n2,waves,angles,N::Integer,Nc::Integer;
                           backend=:cpu,factorization=:li,workers=1)
    isfinite(n2) && n2 > 0 || throw(ArgumentError("expected positive output index"))
    modes = tm_scan_modes(p,f,nr,ng,n1,waves,angles,N,Nc;backend,factorization,workers)
    _propagate_scan(p,d,n1,n2,waves,angles,N,Nc,modes...)
end

function fast_rcwa_TM(p::Float32,f::Float32,d::Float32,nr::Float32,ng::Float32,
                      n1::Float32,n2::Float32,waves::AbstractVector{Float32},
                      angles::AbstractVector{Float32},N::Integer,Nc::Integer;
                      eigensolver=:cpu,kwargs...)
    fast_rcwa_TM_scan(p,f,d,nr,ng,n1,n2,waves,angles,N,Nc;backend=eigensolver,kwargs...)
end

function fast_rcwa_TM(p::Float32,f::Float32,d::Float32,nr::Float32,ng::Float32,
                      n1::Float32,n2::Float32,wave::Float32,angle::Float32,
                      N::Integer,Nc::Integer;kwargs...)
    r,t = fast_rcwa_TM(p,f,d,nr,ng,n1,n2,[wave],[angle],N,Nc;kwargs...)
    return vec(r),vec(t)
end

rcwa_TE(p,f,d,nr,ng,n1,n2,wave,angle,N::Integer;kwargs...) =
    fast_rcwa_TE(p,f,d,nr,ng,n1,n2,wave,angle,N,N;kwargs...)
rcwa_TM(p,f,d,nr,ng,n1,n2,wave,angle,N::Integer;kwargs...) =
    fast_rcwa_TM(p,f,d,nr,ng,n1,n2,wave,angle,N,N;kwargs...)
