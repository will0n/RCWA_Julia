"""
    rcwa_TE(p, f, d, nr, ng, n1, n2, λ, θ, N; kwargs...)

Full-order TE diffraction. Use consistent units for period, depth and
wavelength, and radians for incidence. Forward backend options unchanged.
"""
rcwa_TE(p,f,d,nr,ng,n1,n2,λ,θ,N::Integer; kwargs...) =
    fast_rcwa_TE(p,f,d,nr,ng,n1,n2,λ,θ,N,N; kwargs...)

"""
    rcwa_TM(p, f, d, nr, ng, n1, n2, λ, θ, N; kwargs...)

Full-order TM diffraction. Use the backend's fast solver with Nc=N,
including its default factorization and any explicit keyword options.
"""
rcwa_TM(p,f,d,nr,ng,n1,n2,λ,θ,N::Integer; kwargs...) =
    fast_rcwa_TM(p,f,d,nr,ng,n1,n2,λ,θ,N,N; kwargs...)
