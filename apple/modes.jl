# Keep IPT dispatch local to standalone modes. ApplScalar (diffraction)
# retains its original TE solver and the historical TM default.
module HostModes
using LinearAlgebra
const _TM_MODE_DEFAULT = :li
include("../common/tm_geometry.jl")
include("../cpu/modes.jl")
include("../cpu/ipt.jl")
end
using .HostModes: xcorr_centered, _cpu_tm_modes, _tm_convolution, _tm_setup,
                  _tm_cpu_modes, _tm_entry, _tm_geometry

function _mode_args(a,lo,hi,k)
    p,f,nr,ng,n1,n2,w,theta=a
    all(isfinite,a) && all(>(0),(p,nr,ng,n1,w)) && 0<=f<=1 ||
        throw(ArgumentError("expected finite inputs, positive indices, period and wavelength, and 0 ≤ f ≤ 1"))
    HostModes._mode_count(Int(lo),Int(hi),k)
end

# Float32 Littrow inputs, promoted to Float64, may no longer be tied at
# double precision. Include the partner without changing the physical angle
# or relaxing any of the double-precision acceptance tests.
function _paired_ipt(a,lo,hi,k)
    p,f,nr,ng,n1,_,w,t=Float64.(a)
    H=HostModes._te_mode_operator(p,f,nr,ng,n1,w,t,lo:hi)
    paired=isodd(k) && k<size(H,1) && isapprox(abs(2n1*p*sin(t)),w;rtol=8eps(eltype(a)))
    # The shared iteration uses at least five anchors, even for k=1,3.
    requested=paired ? min(size(H,1),max(6,k+1)) : k
    v,U,accepted=HostModes._ipt_te_modes(H,requested)
    paired ? (v[1:k],U[:,1:k],accepted) : (v,U,accepted)
end

# Keep the host operator and decomposition in Float64, round just once.
function _host_modes(a::NTuple{8,T},lo,hi,k,factor,solver) where T
    args=Float64.(a)
    p,f,nr,ng,n1,_,w,t=args
    full=k==hi-lo+1
    q,U = if solver===:ipt && !full
        vals,V,_=_paired_ipt(a,lo,hi,k)
        sqrt.(complex.(-vals)),V
    elseif factor===:te && full && k>=31
        H=HostModes._te_mode_operator(p,f,nr,ng,n1,w,t,lo:hi)
        vals,V=LAPACK.syevd!('V','U',H)
        sqrt.(complex.(-vals)),V
    elseif factor===:te
        HostModes.modes_TE(args...,lo,hi;nmodes=k)
    elseif full && k>=64
        H,L,P,_,R=HostModes._tm_mode_operator(p,f,nr,ng,n1,w,t,lo:hi,factor)
        vals,V=LAPACK.syevd!('V','U',H)
        W=factor===:li ? ldiv!(R',V) : lmul!(L,V)
        HostModes._normalized_tm_modes(vals,W,P,factor)
    else
        HostModes.modes_TM(args...,lo,hi;nmodes=k,factorization=factor)
    end
    T===Float64 ? (q,U) : (ComplexF32.(q),Float32.(U))
end

function modes_TE(p::T,f::T,nr::T,ng::T,n1::T,n2::T,w::T,theta::T,lo::Integer,hi::Integer;
                  nmodes=Int(hi)-Int(lo)+1,eigensolver=:cpu,kwargs...) where {T<:Union{Float32,Float64}}
    a=(p,f,nr,ng,n1,n2,w,theta)
    n,k=_mode_args(a,lo,hi,nmodes)
    _standalone(a,Int(lo),Int(hi),k,:te,eigensolver;kwargs...)
end

function modes_TM(p::T,f::T,nr::T,ng::T,n1::T,n2::T,w::T,theta::T,lo::Integer,hi::Integer;
                  nmodes=Int(hi)-Int(lo)+1,eigensolver=:cpu,factorization=:li,
                  kwargs...) where {T<:Union{Float32,Float64}}
    factorization in (:li,:strict,:direct_p) || throw(ArgumentError("unsupported TM factorization"))
    a=(p,f,nr,ng,n1,n2,w,theta)
    n,k=_mode_args(a,lo,hi,nmodes)
    _standalone(a,Int(lo),Int(hi),k,factorization,eigensolver;kwargs...)
end
