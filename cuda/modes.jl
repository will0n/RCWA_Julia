# Share the host operator builders without exporting host methods into CUDA.
module HostModes
using LinearAlgebra
import ..RCWA_CUDA: _tm_convolution
const _TM_MODE_DEFAULT = :li
include("../cpu/modes.jl")
end

function _mode_backend(s,pol,n,k,T)
    if s === :auto
        (T === Float64 || n > 81) && return :cpu
        return isodd(n) && isodd(k) ?
            _select_eigensolver(:auto,pol,n÷2,k÷2) : :jacobi
    end
    s === :cpu && return s
    T === Float32 && n <= 81 || throw(ArgumentError("GPU modes require Float32 and at most 81 orders"))
    s === :jacobi && return s
    s === :ipt && pol === :TE && isodd(n) && n>=5 && k<=19 && return s
    throw(ArgumentError("unsupported $pol eigensolver $s for $n orders and $k modes"))
end

# Keep all rows. Restore the TM basis only after selecting the k columns.
function _device_modes(H,k,solver)
    n = size(H,1)
    A = CuArray(Float32.(Symmetric(H)))
    if solver === :ipt
        # The low-level kernel requires odd k. Odd n guarantees k+1 fits.
        vals,W = SmallTEEigen.ipt(A,k+iseven(k),1:n)
        if iseven(k)
            vals,W = vals[1:k],W[:,1:k]
        end
    elseif 4*(2n*n+5*(n+1)) <= 48*1024
        vals,W = SmallTEEigen.jacobi(A,k,1:n;compact=true)
    else
        transform = Matrix{Float32}(I,n,n)
        l,V = SmallTEEigen.jacobi_transformed_batch(reshape(A,n,n,1),k,1:n,CuArray(transform))
        vals,W = vec(l),reshape(V,n,k)
    end
    # Counter accumulated Float32 rotation drift. For Li, R⁻ᵀ maps
    # Euclidean unit columns to unit P-norm columns.
    W ./= sqrt.(sum(abs2,W;dims=1))
    return sqrt.(complex.(-vals)),W
end

function _host_modes(fn,T,args,orders,k;kwargs...)
    q,W = fn(Float64.(args)...,first(orders),last(orders);nmodes=k,kwargs...)
    return CuArray(Complex{T}.(q)),CuArray(T.(W))
end

"Return k propagation constants and all Fourier rows on the CUDA device."
function modes_TE(p::T,f::T,nr::T,ng::T,n1::T,n2::T,λ::T,θ::T,lo::Integer,hi::Integer;
                  nmodes=hi-lo+1,eigensolver=:cpu) where {T<:Union{Float32,Float64}}
    n,k = HostModes._mode_count(lo,hi,nmodes)
    s = _mode_backend(eigensolver,:TE,n,k,T)
    orders = Int(lo):Int(hi)
    s === :cpu && return _host_modes(HostModes.modes_TE,T,(p,f,nr,ng,n1,n2,λ,θ),orders,k)
    HostModes._check_mode_inputs(p,f,nr,ng,n1,n2,λ,θ)
    H = HostModes._te_mode_operator(Float64.((p,f,nr,ng,n1,λ,θ))...,orders)
    return _device_modes(H,k,s)
end

"Return CUDA TM modes with unit P-norm and all Fourier rows."
function modes_TM(p::T,f::T,nr::T,ng::T,n1::T,n2::T,λ::T,θ::T,lo::Integer,hi::Integer;
                  nmodes=hi-lo+1,eigensolver=:cpu,factorization=:li) where {T<:Union{Float32,Float64}}
    n,k = HostModes._mode_count(lo,hi,nmodes)
    s = _mode_backend(eigensolver,:TM,n,k,T)
    orders = Int(lo):Int(hi)
    s === :cpu && return _host_modes(HostModes.modes_TM,T,(p,f,nr,ng,n1,n2,λ,θ),orders,k;factorization)
    HostModes._check_mode_inputs(p,f,nr,ng,n1,n2,λ,θ)
    H,L,P,_,R = HostModes._tm_mode_operator(Float64.((p,f,nr,ng,n1,λ,θ))...,orders,factorization)
    q,W = _device_modes(H,k,s)
    if factorization === :li
        _cublas.trsm!('L','L','T','N',1f0,CuArray(Matrix{Float32}(R)),W)
    else
        W = CuArray(Matrix{Float32}(L))*W
        PW = CuArray(Float32.(P))*W
        W ./= sqrt.(sum(W .* PW;dims=1))
    end
    return q,W
end
