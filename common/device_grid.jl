const _GRID_FLOAT = Float32
const _GRID_WORKERS = 1
Base.include(@__MODULE__, joinpath(@__DIR__, "grid.jl"))

# Device-specific grid policies can specialize on the matrix array type.
_grid_te_modes(A,Nc,backend,workers) = te_scan_modes(A,Nc;backend,workers)

function _grid_backend(ps,ds,f,nr,ng,n1,n2,λ,angles,N,Nc,orders,workers,
                       ::Val{TM},factorization,eigensolver,batch_size) where TM
    # Only P eigenproblems, regardless of the number of depths. The TE
    # eigenproblem depends on wavelength and period only through λ/p.
    l,W,EW = if TM
        tm_scan_modes(ps,f,nr,ng,n1,fill(λ,length(ps)),angles,N,Nc;
                      backend=eigensolver,factorization,workers)
    else
        A = te_scan_matrices(1f0,f,nr,ng,n1,λ ./ ps,angles,N)
        vals,V = _grid_te_modes(A,Nc,eigensolver,workers)
        vals,V,nothing
    end
    _grid_propagate(ps,ds,n1,n2,λ,angles,N,Nc,l,W,EW,orders,batch_size)
end
