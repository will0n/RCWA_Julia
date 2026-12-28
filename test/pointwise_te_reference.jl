# Snapshot from e1dbd3c:rcwa_CUDA.jl and experimental/te_scan.jl.
# Shared assembly and eigensolvers are supplied by rcwa_CUDA.jl.

function pointwise_fast_rcwa_TE(p::Float32, f::Float32, d::Float32, nr::Float32, ng::Float32,
    n1::Float32, n2::Float32, λ::Float32, θ::Float32, N::Int32, Nc::Int32;
    eigensolver=:cpu, modes=nothing)

    0 <= Nc <= N || throw(ArgumentError("expected 0 <= Nc <= N"))
    #M = 2*N+1 #total number of diffraction orders
    ind0 = N+1 #index of the 0th order
    #EYE = CuArray(Matrix(I, M, M))
    k0 = 2f0*Float32(pi)/λ
    orders = CuArray(collect(-N:N))
    kx0, step = n1*sin(θ), λ/p
    kx = @. kx0 - orders*step
    kx_2a = kx.^2
    M = 2*Nc+1 #total number of diffraction orders
    # A supplied mode pair must belong to these same physical parameters.
    # Parameter-scan callers can assemble and solve all matrices in one batch.
    qsqr,w = if isnothing(modes)
        eps0 = nr^2*f + ng^2*(1-f)
        Eps = [(nr^2-ng^2) * sinc(f*i) * f for i=1:(2*N)]
        E = cuda_toeplitz([[eps0];Eps],[[eps0];Eps])
        A = Diagonal(kx_2a) - E
        _te_modes(eigensolver, A, M, (ind0-Nc):(ind0+Nc))
    else
        length(modes[1]) == M && size(modes[2]) == (M,M) ||
            throw(DimensionMismatch("expected $M values and a $M by $M mode matrix"))
        modes
    end
    #display(Array(-qsqr)[1:3])
    q = sqrt.(complex.(qsqr))
    #display(q)

    #q = q[1:M]
    CUDA.@allowscalar kx_2 = @views kx_2a[(ind0-Nc):(ind0+Nc)]
    ind0 = Nc+1 #new index of the 0th order

    q_gpu = q isa CuArray ? q : CuArray(q)
    W = w isa CuArray ? w : CuArray(w)
    V = W .* reshape(q_gpu, 1, :)
    #X = CuArray(Diagonal(exp.(-k0*d.*q)))
    X = Diagonal(exp.(-k0*d.*q_gpu))
    y1 = map(sqrt_m, n1^2 .- kx_2)
    Y1 = Diagonal(y1)
    y2 = map(sqrt_m, n2^2 .- kx_2)
    Y2 = Diagonal(y2)
    Y1W = ComplexF32(0, 1).*(Y1*W)
    M1 = Y1W + V
    M2 = (Y1W - V)*X
    Y2W = ComplexF32(0, 1).*(Y2*W)
    M3 = (Y2W - V)*X
    M4 = Y2W + V

    AA = [[M1 M2]; [M3 M4]]
    nc = n1*cos(θ)
    CUDA.@allowscalar vt = ComplexF32(0, 1)*(nc + y1[ind0])
    #CUDA.@allowscalar vt = ComplexF32(0, 1)*(nc + view(y1,ind0))
    VDa = zeros(ComplexF32, 2*M)
    VDa[ind0] = vt
    VD = CuArray(VDa)
    VC = AA \ VD #solve A*VC = VD
    Vinca = zeros(ComplexF32, M)
    Vinca[ind0] = one(ComplexF32)
    Vinc = CuArray(Vinca)
    WX = W*X
    VT = [WX W]*VC
    VR = [W WX]*VC - Vinc
    #nc = n1*cos(θ)
    DR::CuArray{Float32} = abs2.(VR) .* real(y1./nc)
    DT::CuArray{Float32} = abs2.(VT) .* real(y2./nc)
    return DR,DT
end

function pointwise_propagate_te_scan(p,f,d,nr,ng,n1,n2,wavelengths,angles,N,Nc,values,vectors)
    batch = length(wavelengths)
    DR,DT = CUDA.zeros(Float32,2Nc+1,batch),CUDA.zeros(Float32,2Nc+1,batch)
    for point in 1:batch
        modes = (view(values,:,point),view(vectors,:,:,point))
        r,t = pointwise_fast_rcwa_TE(p,f,d,nr,ng,n1,n2,wavelengths[point],angles[point],Int32(N),Int32(Nc);modes=modes)
        copyto!(view(DR,:,point),r)
        copyto!(view(DT,:,point),t)
    end
    return DR,DT
end

"Complete TE scan: GPU assembly, checked batch eigenpairs, then per-point propagation."
function pointwise_fast_rcwa_TE_scan(p::Float32,f::Float32,d::Float32,nr::Float32,ng::Float32,
                           n1::Float32,n2::Float32,wavelengths::Vector{Float32},
                           angles::Vector{Float32},N::Integer,Nc::Integer;
                           backend=:cpu,workers=1,restart_interval=16)
    0 <= Nc <= N || throw(ArgumentError("expected 0 <= Nc <= N"))
    A = te_scan_matrices(p,f,nr,ng,n1,wavelengths,angles,N)
    l,V = te_scan_modes(A,Nc;backend=backend,workers=workers,restart_interval=restart_interval)
    return pointwise_propagate_te_scan(p,f,d,nr,ng,n1,n2,wavelengths,angles,N,Nc,l,V)
end
