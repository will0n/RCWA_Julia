Base.include(@__MODULE__, joinpath(@__DIR__, "..", "common", "tm_geometry.jl"))

function _tm_assemble_kernel!(H,c,params)
    z = (blockIdx().x-1)*blockDim().x + threadIdx().x
    if z <= length(H)
        n = size(H,1)
        i,j,b = (z-1)%n+1, ((z-1)÷n)%n+1, (z-1)÷(n*n)+1
        @inbounds a,step = params[1,b],params[2,b]
        @inbounds H[z] = Float32(_tm_entry(c,i,j,a*a,a*step,step*step))
    end
    return
end

"""
    tm_scan_modes(p,f,nr,ng,n1,waves,angles,N,Nc; backend=:cpu, factorization=:li, workers=1)

Return GPU arrays (q², W, EW) for paired points, with W in the physical
Fourier basis. The third array gives V = EW * diag(q). Select :li for
Li's inverse rule, :strict for the previous CUDA operator, or :direct_p
to compare the direct reciprocal-permittivity product.
"""
function tm_scan_modes(p,f,nr,ng,n1,waves,angles,N::Integer,Nc::Integer;
                       backend=:cpu,factorization=:li,workers=1)
    backend = _select_eigensolver(backend,:TM,N,Nc)
    (;geom,params,rows,n,k,batch) = _tm_setup(p,f,nr,ng,n1,waves,angles,N,Nc,
                                             backend,factorization,workers)
    vals,W = if backend == :cpu
        map(CuArray, _tm_cpu_modes(geom,params,rows,Int(workers)))
    else
        H = CuArray{Float32}(undef,n,n,batch)
        coeff,ab = CuArray(geom.coeff),CuArray(params)
        @cuda threads=256 blocks=cld(length(H),256) _tm_assemble_kernel!(H,coeff,ab)
        SmallTEEigen.jacobi_transformed_batch(H,k,rows,CuArray(Float32.(geom.S)))
    end

    # Apply one common material operator to all k*batch columns at once.
    field = CuArray(Float32.(geom.field))
    Wflat = reshape(W,k,:)
    if factorization == :li
        EW = field*Wflat
    else
        EW = copy(Wflat)
        _cublas.trsm!('L','L','N','N',1f0,field,EW)
        _cublas.trsm!('L','L','T','N',1f0,field,EW)
    end
    return vals,W,reshape(EW,k,k,batch)
end

function fast_rcwa_TM_scan(p::Float32,f::Float32,d::Float32,nr::Float32,ng::Float32,
                           n1::Float32,n2::Float32,waves::Vector{Float32},
                           angles::Vector{Float32},N::Integer,Nc::Integer;
                           backend=:cpu,factorization=:li,workers=1)
    isfinite(n2) && n2 > 0 || throw(ArgumentError("expected positive output index"))
    vals,W,EW = tm_scan_modes(p,f,nr,ng,n1,waves,angles,N,Nc;backend,factorization,workers)
    return _propagate_scan(p,d,n1,n2,waves,angles,N,Nc,vals,W,EW)
end

"""
    fast_rcwa_TM(p,f,d,nr,ng,n1,n2,waves,angles,N,Nc;
                 eigensolver=:cpu, factorization=:li, workers=1)

Use MKL (:cpu) or GPU Jacobi (:jacobi, N ≤ 40) with batched GPU propagation.
Scalar inputs return vectors. Paired Float32 vectors return matrices whose
columns are the scan points. Scalar inputs accept boundary=:auto, :tiled
(Nc ≤ 15), or :cublas. See tm_scan_modes for the three discretizations.
"""
function fast_rcwa_TM(p::Float32,f::Float32,d::Float32,nr::Float32,ng::Float32,
                      n1::Float32,n2::Float32,waves::Vector{Float32},
                      angles::Vector{Float32},N::Integer,Nc::Integer;
                      eigensolver=:cpu,factorization=:li,workers=1)
    fast_rcwa_TM_scan(p,f,d,nr,ng,n1,n2,waves,angles,N,Nc;
                      backend=eigensolver,factorization,workers)
end

function fast_rcwa_TM(p::Float32,f::Float32,d::Float32,nr::Float32,ng::Float32,
                      n1::Float32,n2::Float32,wave::Float32,angle::Float32,
                      N::Integer,Nc::Integer;eigensolver=:cpu,factorization=:li,
                      workers=1,boundary=:auto)
    isfinite(n2) && n2 > 0 || throw(ArgumentError("expected positive output index"))
    vals,W,EW = tm_scan_modes(p,f,nr,ng,n1,[wave],[angle],N,Nc;
                              backend=eigensolver,factorization,workers)
    return _propagate_single(p,d,n1,n2,wave,angle,N,Nc,vals,W,EW,boundary)
end
