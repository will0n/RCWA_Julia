# Each backend supplies _grid_backend. Only the last dimension is selected
# by orders: it never changes the Fourier matrix or the interface truncation.
"""
    rcwa_TE_grid(periods, depths, f, nr, ng, n1, n2, λ, N;
                 incidence=:littrow, Nc=N, orders=-Nc:Nc, workers=_GRID_WORKERS,
                 eigensolver=:cpu, batch_size=:auto)

Return (DR, DT) with axes (period, depth, requested order). Incidence is
positive first-order Littrow, a fixed angle in radians, or one angle per period.
Set batch_size to a positive integer to override the GPU backend's adaptive limit.
CPU grids default to workers=:auto, GPU grids to one host worker.
"""
function rcwa_TE_grid(periods,depths,f,nr,ng,n1,n2,λ,N::Integer;kwargs...)
    _grid_input(Val(false),periods,depths,f,nr,ng,n1,n2,λ,N,nothing;kwargs...)
end

"Period × depth TM scan. Same arguments as rcwa_TE_grid, plus factorization=:li."
function rcwa_TM_grid(periods,depths,f,nr,ng,n1,n2,λ,N::Integer;factorization=:li,kwargs...)
    factorization in (:li,:strict,:direct_p) || throw(ArgumentError("invalid TM factorization"))
    _grid_input(Val(true),periods,depths,f,nr,ng,n1,n2,λ,N,factorization;kwargs...)
end

# Device backends specialize the integer signature. CPU backends do not batch propagation.
_grid_auto_batch(total,Nc) = 1024

function _grid_input(tm,periods,depths,f,nr,ng,n1,n2,λ,N,factorization;
                     Nc::Integer=N,orders=nothing,incidence=:littrow,
                     workers=_GRID_WORKERS,eigensolver=:cpu,batch_size=:auto)
    0 <= Nc <= N || throw(ArgumentError("expected 0 ≤ Nc ≤ N"))
    N,Nc = Int(N),Int(Nc)
    if workers === :auto && _GRID_WORKERS === :auto
        workers = _cpu_grid_workers(length(periods),length(depths),N,Nc)
    end
    workers isa Integer && 1 <= workers <= Threads.nthreads(:default) ||
        throw(ArgumentError("invalid grid worker count"))
    batch_size === :auto || (batch_size isa Integer && batch_size > 0) ||
        throw(ArgumentError("batch_size must be :auto or a positive integer"))
    T = _GRID_FLOAT
    f,nr,ng,n1,n2,λ = T.((f,nr,ng,n1,n2,λ))
    ps,ds = collect(T,periods),collect(T,depths)
    os = isnothing(orders) ? collect(-Nc:Nc) : collect(Int,orders)
    valid(x) = isfinite(x) && x > 0
    ps isa Vector && !isempty(ps) && all(valid,ps) || throw(ArgumentError("invalid periods"))
    ds isa Vector && !isempty(ds) && all(x->isfinite(x) && x>=0,ds) ||
        throw(ArgumentError("invalid depths"))
    os isa Vector && !isempty(os) && all(x->-Nc<=x<=Nc,os) ||
        throw(ArgumentError("orders must lie in -Nc:Nc"))
    0 <= f <= 1 && all(valid,(nr,ng,n1,n2,λ)) || throw(ArgumentError("invalid material or wavelength"))
    angles = if incidence === :littrow
        s = λ ./ (2*n1 .* ps)
        all(x->x<1,s) || throw(ArgumentError("Littrow requires λ < 2n1*p at every period"))
        asin.(s)
    elseif incidence isa Real
        fill(T(incidence),length(ps))
    elseif incidence isa AbstractVector
        length(incidence)==length(ps) || throw(DimensionMismatch("expected one angle per period"))
        collect(T,incidence)
    else
        throw(ArgumentError("expected :littrow, radians or an angle vector"))
    end
    all(x->abs(x)<T(pi/2),angles) || throw(ArgumentError("incidence must be within (-π/2,π/2)"))
    total = length(ps)*length(ds)
    limit = batch_size === :auto ? _grid_auto_batch(total,Nc) : Int(min(batch_size,total))
    _grid_backend(ps,ds,f,nr,ng,n1,n2,λ,angles,N,Nc,os,Int(workers),tm,
                  factorization,eigensolver,limit)
end
