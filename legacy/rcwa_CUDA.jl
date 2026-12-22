using LinearAlgebra
using ToeplitzMatrices:Toeplitz
using CUDA
using MKL

function sqrt_m(x::Float64) #modified sqrt for k_{1,zi} and k_{2,zi}
    y::ComplexF64 = 0
    if x>=0
        y = sqrt(x)
    else
        y = -sqrt(complex(x))
    end
    return y
end

"""
    rcwa_TE(p::Float64, f::Float64, d::Float64, nr::Float64, ng::Float64, 
    n1::Float64, n2::Float64, λ::Float64, θ::Float64, N::Float64)

    p for period, f for fill factor, d for depth
    nr,ng,n1,n2 for refractive indices of ridge, groove, incident and output sides
    λ for incident wavelength, θ for incident angle, N for max diffraction order
    unit of p, d, λ should be same
"""
function rcwa_TE(p::Float64, f::Float64, d::Float64, nr::Float64, ng::Float64, 
    n1::Float64, n2::Float64, λ::Float64, θ::Float64, N::Int64)

    M = 2*N+1 #total number of diffraction orders
    ind0 = N+1 #index of the 0th order
    #EYE = CuArray(Matrix(I, M, M))
    k0 = 2*pi/λ
    eps0 = nr^2*f + ng^2*(1-f)
    Eps = [(nr^2-ng^2) * sinc(f*i) * f for i=1:(2*N)]
    E = CuArray(Toeplitz([[eps0];Eps],[[eps0];Eps]))
    kx = CUDA.map(x -> n1 * sin(θ) - x * (λ/p), -N:N)
    kx_2 = kx.^2
    #KX = Diagonal(kx)
    KX_2 = Diagonal(kx.^2)
    A = KX_2 - E
    qsqr,w = eigen(Symmetric(Array(A)));
    q = sqrt.(complex.(qsqr))

    Q = CuArray(Diagonal(q))
    W = CuArray(w)
    V = W*Q
    #X = CuArray(Diagonal(exp.(-k0*d.*q)))
    X = Diagonal(exp.(-k0*d.*CuArray(q)))
    y1 = map(sqrt_m, n1^2 .- kx_2)
    Y1 = Diagonal(y1)
    y2 = map(sqrt_m, n2^2 .- kx_2)
    Y2 = Diagonal(y2)
    Y1W = 1.0im.*(Y1*W)
    M1 = Y1W + V
    M2 = (Y1W - V)*X
    Y2W = 1.0im.*(Y2*W)
    M3 = (Y2W - V)*X
    M4 = Y2W + V

    AA = [[M1 M2]; [M3 M4]]
    nc = n1*cos(θ)
    #CUDA.@allowscalar vt = 1.0im*(nc + y1[ind0])
    CUDA.@allowscalar vt = 1.0im*(nc + @views y1[ind0])
    VDa = complex.(zeros(2*M))
    VDa[ind0] = vt
    VD = CuArray(VDa)
    VC = AA \ VD #solve A*VC = VD
    Vinca = complex.(zeros(M))
    Vinca[ind0] = complex(1.0)
    Vinc = CuArray(Vinca)
    WX = W*X
    VT = [WX W]*VC
    VR = [W WX]*VC - Vinc
    #nc = n1*cos(θ)
    DR::CuArray{Float64} = abs2.(VR) .* real(y1./nc)
    DT::CuArray{Float64} = abs2.(VT) .* real(y2./nc)
    #DR::Array{Float64} = Array(abs2.(VR) .* real(y1./nc))
    #DT::Array{Float64} = Array(abs2.(VT) .* real(y2./nc))
    return DR,DT
end

function rcwa_TM(p::Float64, f::Float64, d::Float64, nr::Float64, ng::Float64, 
    n1::Float64, n2::Float64, λ::Float64, θ::Float64, N::Int64)

    
    M = 2*N+1 #total number of diffraction orders
    ind0 = N+1 #index of the 0th order
    #EYE = CuArray(Matrix(I, M, M))
    k0 = 2*pi/λ
    eps0 = nr^2*f + ng^2*(1-f)
    Eps = [(nr^2-ng^2) * sinc(f*i) * f for i=1:(2*N)]
    E = CuArray(Toeplitz([[eps0];Eps],[[eps0];Eps]))
    kx = CuArray([n1 * sin(θ) - i * (λ/p) for i=-N:N])
    kx_2 = kx.^2
    KX = Diagonal(kx)
    EB = E*KX*(E\KX) - E
    qsqr,w = eigen(Array(EB));
    #display(Array(-qsqr)[1:3])
    q = sqrt.(complex.(qsqr))
    Q = CuArray(Diagonal(q))
    W = CuArray(w)
    V = (E\W)*Q
    #X = CuArray(Diagonal(exp.(-k0*d.*q)))
    X = Diagonal(exp.(-k0*d.*CuArray(q)))
    y1 = map(sqrt_m, n1^2 .- kx_2)./n1^2
    Y1 = Diagonal(y1)
    y2 = map(sqrt_m, n2^2 .- kx_2)./n2^2
    Y2 = Diagonal(y2)
    Y1W = 1.0im.*(Y1*W)
    M1 = Y1W + V
    M2 = (Y1W - V)*X
    Y2W = 1.0im.*(Y2*W)
    M3 = (Y2W - V)*X
    M4 = Y2W + V

    AA = [[M1 M2]; [M3 M4]]
    #nc = cos(θ)/n1
    #CUDA.@allowscalar vt = 1.0im*(nc + y1[ind0])
    CUDA.@allowscalar vt = 1.0im*(cos(θ)/n1 + @views y1[ind0])
    VDa = complex.(zeros(2*M))
    VDa[ind0] = vt
    VD = CuArray(VDa)
    VC = AA \ VD #solve A*VC = VD
    Vinca = complex.(zeros(M))
    Vinca[ind0] = complex(1.0)
    Vinc = CuArray(Vinca)
    WX = W*X
    VT = [WX W]*VC
    VR = [W WX]*VC - Vinc
    nci = n1/cos(θ)
    DR::CuArray{Float64} = abs2.(VR) .* real(y1.*nci)
    DT::CuArray{Float64} = abs2.(VT) .* real(y2.*nci)
    return DR,DT
end

function fast_rcwa_TE(p::Float64, f::Float64, d::Float64, nr::Float64, ng::Float64, 
    n1::Float64, n2::Float64, λ::Float64, θ::Float64, N::Int64, Nc::Int64)

    #M = 2*N+1 #total number of diffraction orders
    ind0 = N+1 #index of the 0th order
    #EYE = CuArray(Matrix(I, M, M))
    k0 = 2*pi/λ
    eps0 = nr^2*f + ng^2*(1-f)
    Eps = [(nr^2-ng^2) * sinc(f*i) * f for i=1:(2*N)]
    E = CuArray(Toeplitz([[eps0];Eps],[[eps0];Eps]))
    kx = CuArray([n1 * sin(θ) - i * (λ/p) for i=-N:N])
    kx_2a = kx.^2
    KX_2 = Diagonal(kx_2a)
    A = KX_2 - E
    #qsqr,w = eigen(Symmetric(Array(A)));
    M = 2*Nc+1 #total number of diffraction orders
    qsqr,w = eigen(Symmetric(Array(A)), 1:M);
    #display(Array(-qsqr)[1:3])
    q = sqrt.(complex.(qsqr))
    #display(q)
    
    #q = q[1:M]
    w = w[ind0-Nc:ind0+Nc,:]
    CUDA.@allowscalar kx_2 = @views kx_2a[(ind0-Nc):(ind0+Nc)]
    ind0 = Nc+1 #new index of the 0th order

    Q = CuArray(Diagonal(q))
    W = CuArray(w)
    V = W*Q
    #X = CuArray(Diagonal(exp.(-k0*d.*q)))
    X = Diagonal(exp.(-k0*d.*CuArray(q)))
    y1 = map(sqrt_m, n1^2 .- kx_2)
    Y1 = Diagonal(y1)
    y2 = map(sqrt_m, n2^2 .- kx_2)
    Y2 = Diagonal(y2)
    Y1W = 1.0im.*(Y1*W)
    M1 = Y1W + V
    M2 = (Y1W - V)*X
    Y2W = 1.0im.*(Y2*W)
    M3 = (Y2W - V)*X
    M4 = Y2W + V

    AA = [[M1 M2]; [M3 M4]]
    nc = n1*cos(θ)
    CUDA.@allowscalar vt = 1.0im*(nc + y1[ind0])
    #CUDA.@allowscalar vt = 1.0im*(nc + view(y1,ind0))
    VDa = complex.(zeros(2*M))
    VDa[ind0] = vt
    VD = CuArray(VDa)
    VC = AA \ VD #solve A*VC = VD
    Vinca = zeros(M)
    Vinca[ind0] = complex(1.0)
    Vinc = CuArray(Vinca)
    WX = W*X
    VT = [WX W]*VC
    VR = [W WX]*VC - Vinc
    #nc = n1*cos(θ)
    DR::CuArray{Float64} = abs2.(VR) .* real(y1./nc)
    DT::CuArray{Float64} = abs2.(VT) .* real(y2./nc)
    return DR,DT
end

function fast_rcwa_TM(p::Float64, f::Float64, d::Float64, nr::Float64, ng::Float64, 
    n1::Float64, n2::Float64, λ::Float64, θ::Float64, N::Int64, Nc::Int64)
    #M = 2*N+1 #total number of diffraction orders
    ind0 = N+1 #index of the 0th order
    #EYE = CuArray(Matrix(I, M, M))
    k0 = 2*pi/λ
    eps0 = nr^2*f + ng^2*(1-f)
    Eps = [(nr^2-ng^2) * sinc(f*i) * f for i=1:(2*N)]
    E = CuArray(Toeplitz([[eps0];Eps],[[eps0];Eps]))
    kx = CuArray([n1 * sin(θ) - i * (λ/p) for i=-N:N])
    kx_2a = kx.^2
    KX = Diagonal(kx)
    EB = Array(E*KX*(E\KX) - E) #EB is not Symmetric
    M = 2*Nc+1 #total number of diffraction orders
    #qsqr,w = eigen(Array(EB));
    #qsqr,w = eigen(Symmetric(Array(EB)), 1:M);
    vals = eigvals(EB)
    vecs = eigvecs(EB)
    qsqr = @views vals[1:M]
    w = @views vecs[:,1:M]
    #display(Array(-qsqr)[1:3])
    q = sqrt.(complex.(qsqr))
    w = @views w[ind0-Nc:ind0+Nc,:]
    CUDA.@allowscalar kx_2 = @views kx_2a[(ind0-Nc):(ind0+Nc)]
    ind0 = Nc+1 #new index of the 0th order

    
    Q = CuArray(Diagonal(q))
    W = CuArray(w)
    CUDA.@allowscalar EE = @views E[1:M,1:M]
    V = (EE\W)*Q
    #X = CuArray(Diagonal(exp.(-k0*d.*q)))
    X = Diagonal(exp.(-k0*d.*CuArray(q)))
    y1 = map(sqrt_m, n1^2 .- kx_2)./n1^2
    Y1 = Diagonal(y1)
    y2 = map(sqrt_m, n2^2 .- kx_2)./n2^2
    Y2 = Diagonal(y2)
    Y1W = 1.0im.*(Y1*W)
    M1 = Y1W + V
    M2 = (Y1W - V)*X
    Y2W = 1.0im.*(Y2*W)
    M3 = (Y2W - V)*X
    M4 = Y2W + V

    AA = [[M1 M2]; [M3 M4]]
    #nc = cos(θ)/n1
    #CUDA.@allowscalar vt = 1.0im*(nc + y1[ind0])
    CUDA.@allowscalar vt = 1.0im*(cos(θ)/n1 + @views y1[ind0])
    VDa = complex.(zeros(2*M))
    VDa[ind0] = vt
    VD = CuArray(VDa)
    VC = AA \ VD #solve A*VC = VD
    Vinca = complex.(zeros(M))
    Vinca[ind0] = complex(1.0)
    Vinc = CuArray(Vinca)
    WX = W*X
    VT = [WX W]*VC
    VR = [W WX]*VC - Vinc
    nci = n1/cos(θ)
    DR::CuArray{Float64} = abs2.(VR) .* real(y1.*nci)
    DT::CuArray{Float64} = abs2.(VT) .* real(y2.*nci)
    return DR,DT
end

function modes_TE(p::Float64, f::Float64, nr::Float64, ng::Float64, 
    n1::Float64, n2::Float64, λ::Float64, θ::Float64, O1::Int64, O2::Int64)

    M = O2-O1+1 #total number of diffraction orders
    #ind0 = N+1 #index of the 0th order
    #EYE = CuArray(Matrix(I, M, M))
    k0 = 2*pi/λ
    eps0 = nr^2*f + ng^2*(1-f)
    Eps = [(nr^2-ng^2) * sinc(f*i) * f for i=1:(M-1)]
    E = Toeplitz([[eps0];Eps],[[eps0];Eps])
    kx = [n1 * sin(θ) - i * (λ/p) for i=O1:O2]
    kx_2 = kx.^2
    #KX = Diagonal(kx)
    KX_2 = Diagonal(kx.^2)
    A = KX_2 - E
    qsqr,w = eigen(Symmetric(A));
    #display(Array(-qsqr)[1:3])
    q = sqrt.(complex.(-qsqr))
    for i = 1:M
        s = abs(@views(q[i]))*norm(@views(w[:,i]))
        w[:,i] ./= s
    end
    return q,w
end
