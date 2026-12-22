# Snapshot of fast_rcwa_TM from e1dbd3c:rcwa_CUDA.jl, renamed only.
function pointwise_fast_rcwa_TM(p::Float32, f::Float32, d::Float32, nr::Float32, ng::Float32,
    n1::Float32, n2::Float32, λ::Float32, θ::Float32, N::Int32, Nc::Int32)
    #M = 2*N+1 #total number of diffraction orders
    ind0 = N+1 #index of the 0th order
    #EYE = CuArray(Matrix(I, M, M))
    k0 = 2f0*Float32(pi)/λ
    eps0 = nr^2*f + ng^2*(1-f)
    Eps = [(nr^2-ng^2) * sinc(f*i) * f for i=1:(2*N)]
    E = cuda_toeplitz([[eps0];Eps],[[eps0];Eps])
    orders = CuArray(collect(-N:N))
    kx0, step = n1*sin(θ), λ/p
    kx = @. kx0 - orders*step
    kx_2a = kx.^2
    KX = Diagonal(kx)
    E_factor = lu(E)
    EB = Array(E*KX*(E_factor\CuArray(KX)) - E) #EB is not Symmetric
    M = 2*Nc+1 #total number of diffraction orders
    #qsqr,w = eigen(Array(EB));
    #qsqr,w = eigen(Symmetric(Array(EB)), 1:M);
    modes = eigen(EB)
    vals, vecs = modes.values, modes.vectors
    qsqr = @views vals[1:M]
    w = @views vecs[:,1:M]
    #display(Array(-qsqr)[1:3])
    q = sqrt.(complex.(qsqr))
    w = @views w[ind0-Nc:ind0+Nc,:]
    CUDA.@allowscalar kx_2 = @views kx_2a[(ind0-Nc):(ind0+Nc)]
    ind0 = Nc+1 #new index of the 0th order


    q_gpu = CuArray(q)
    W = CuArray(w)
    # Truncation changes the system: a submatrix needs its own factorization.
    EE_factor = Nc == N ? E_factor : lu(CuArray(@view E[1:M, 1:M]))
    V = (EE_factor\W) .* reshape(q_gpu, 1, :)
    #X = CuArray(Diagonal(exp.(-k0*d.*q)))
    X = Diagonal(exp.(-k0*d.*q_gpu))
    y1 = map(sqrt_m, n1^2 .- kx_2)./n1^2
    Y1 = Diagonal(y1)
    y2 = map(sqrt_m, n2^2 .- kx_2)./n2^2
    Y2 = Diagonal(y2)
    Y1W = ComplexF32(0, 1).*(Y1*W)
    M1 = Y1W + V
    M2 = (Y1W - V)*X
    Y2W = ComplexF32(0, 1).*(Y2*W)
    M3 = (Y2W - V)*X
    M4 = Y2W + V

    AA = [[M1 M2]; [M3 M4]]
    #nc = cos(θ)/n1
    #CUDA.@allowscalar vt = ComplexF32(0, 1)*(nc + y1[ind0])
    CUDA.@allowscalar vt = ComplexF32(0, 1)*(cos(θ)/n1 + @views y1[ind0])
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
    nci = n1/cos(θ)
    DR::CuArray{Float32} = abs2.(VR) .* real(y1.*nci)
    DT::CuArray{Float32} = abs2.(VT) .* real(y2.*nci)
    return DR,DT
end
