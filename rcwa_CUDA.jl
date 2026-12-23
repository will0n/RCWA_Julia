using LinearAlgebra
using ToeplitzMatrices:Toeplitz
using CUDA
using MKL

if !isdefined(@__MODULE__, :SmallTEEigen)
    Base.include(@__MODULE__, joinpath(@__DIR__, "experimental", "small_eigen.jl"))
end
if !isdefined(@__MODULE__, :CPUScan)
    Base.include(@__MODULE__, joinpath(@__DIR__, "experimental", "cpu_scan.jl"))
end

function sqrt_m(x::Float32) #modified sqrt for k_{1,zi} and k_{2,zi}
    y::ComplexF32 = 0
    if x>=0
        y = sqrt(x)
    else
        y = -sqrt(complex(x))
    end
    return y
end

Base.include(@__MODULE__, joinpath(@__DIR__, "te_propagation_kernels.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "experimental", "te_scan.jl"))

@views function _toeplitz_kernel!(T, c, r)
    m, n = size(T)
    
    # 计算当前线程负责的全局索引 (i, j)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    # 边界检查，防止线程访问越界
    if i <= m && j <= n
        if i >= j
            # 如果在主对角线或其下方，值由第一列 c 决定
            T[i, j] = c[i - j + 1]
        else
            # 如果在主对角线上方，值由第一行 r 决定
            T[i, j] = r[j - i + 1]
        end
    end
    
    return
end

function cuda_toeplitz(c::AbstractVector, r::AbstractVector)
    # 2. 输入验证
    if c[1] != r[1]
        throw(ArgumentError("The first element of the column and row vectors must be the same."))
    end

    # 3. 准备数据和参数
    m = length(c)
    n = length(r)
    T_eltype = promote_type(eltype(c), eltype(r))

    # 将 c 和 r 从 CPU 内存复制到 GPU 显存
    # 这是必要的，因为 Kernel 只能访问 GPU 内存
    c_gpu = CuArray(c)
    r_gpu = CuArray(r)
    
    # 4. 在 GPU 上分配最终的输出矩阵（未初始化）
    T_gpu = CuArray{T_eltype}(undef, m, n)

    # 5. 配置并启动 Kernel
    # 定义每个线程块的线程数 (可以根据GPU架构微调)
    threads_per_block = (16, 16)
    
    # 计算需要的线程块数，确保覆盖整个矩阵
    blocks_x = ceil(Int, m / threads_per_block[1])
    blocks_y = ceil(Int, n / threads_per_block[2])
    num_blocks = (blocks_x, blocks_y)

    # @cuda 宏启动核函数
    @cuda threads=threads_per_block blocks=num_blocks _toeplitz_kernel!(T_gpu, c_gpu, r_gpu)

    return T_gpu
end

"""
    rcwa_TE(p::Float32, f::Float32, d::Float32, nr::Float32, ng::Float32, 
    n1::Float32, n2::Float32, λ::Float32, θ::Float32, N::Integer)

    p for period, f for fill factor, d for depth
    nr,ng,n1,n2 for refractive indices of ridge, groove, incident and output sides
    λ for incident wavelength, θ for incident angle, N for max diffraction order
    unit of p, d, λ should be same
"""
function rcwa_TE(p::Float32, f::Float32, d::Float32, nr::Float32, ng::Float32, 
    n1::Float32, n2::Float32, λ::Float32, θ::Float32, N::Integer)

    N = Int(N)
    N >= 0 || throw(ArgumentError("expected N >= 0"))
    M = 2*N+1 #total number of diffraction orders
    ind0 = N+1 #index of the 0th order
    #EYE = CuArray(Matrix(I, M, M))
    k0 = 2f0*Float32(pi)/λ
    eps0 = nr^2*f + ng^2*(1-f)
    Eps = [(nr^2-ng^2) * sinc(f*i) * f for i=1:(2*N)]
    E = cuda_toeplitz([[eps0];Eps],[[eps0];Eps])
    orders = CuArray(collect(Int32(-N):Int32(N)))
    kx0, step = n1*sin(θ), λ/p
    kx = @. kx0 - orders*step
    kx_2 = kx.^2
    #KX = Diagonal(kx)
    KX_2 = Diagonal(kx_2)
    A = KX_2 - E
    qsqr,w = eigen(Symmetric(Array(A)));
    q = sqrt.(complex.(qsqr))

    q_gpu = CuArray(q)
    W = CuArray(w)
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
    #CUDA.@allowscalar vt = ComplexF32(0, 1)*(nc + y1[ind0])
    CUDA.@allowscalar vt = ComplexF32(0, 1)*(nc + @views y1[ind0])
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
    #DR::Array{Float32} = Array(abs2.(VR) .* real(y1./nc))
    #DT::Array{Float32} = Array(abs2.(VT) .* real(y2./nc))
    return DR,DT
end

"Full-order TM with Li factorization and MKL by default. Use :strict for the previous operator."
function rcwa_TM(p::Float32, f::Float32, d::Float32, nr::Float32, ng::Float32,
                 n1::Float32, n2::Float32, λ::Float32, θ::Float32, N::Integer;
                 eigensolver=:cpu, factorization=:li)
    fast_rcwa_TM(p,f,d,nr,ng,n1,n2,λ,θ,N,N;eigensolver,factorization)
end

# Eigensolver callback contract: (A_gpu, k, rows) -> (lowest_values, vectors[rows,:]).
# Defaults to MKL. Experimental GPU solvers can be supplied without changing TM.
function _te_cpu_modes(A, k, rows)
    F = eigen(Symmetric(Array(A)), 1:k)
    return F.values, F.vectors[rows,:]
end

function _te_modes(solver, A, k, rows)
    solver === :ipt && return SmallTEEigen.ipt(A,k,rows)
    solver === :jacobi && return SmallTEEigen.jacobi(A,k,rows;compact=true)
    solver === :cpu && return _te_cpu_modes(A,k,rows)
    solver isa Symbol && throw(ArgumentError("unknown TE eigensolver $solver"))
    return solver(A,k,rows)
end

"""
    fast_rcwa_TE(..., N, Nc; eigensolver=:cpu, modes=nothing)

Use `:ipt` for adaptive GPU IPT with checked GPU Jacobi fallback
(`2 ≤ N ≤ 40`, `0 ≤ Nc ≤ min(9,N)`), `:jacobi` for compact GPU Jacobi,
or pass a callable accepting (A, k, rows). Precomputed modes take priority.
"""
function fast_rcwa_TE(p::Float32, f::Float32, d::Float32, nr::Float32, ng::Float32, 
    n1::Float32, n2::Float32, λ::Float32, θ::Float32, N::Integer, Nc::Integer;
    eigensolver=:cpu, modes=nothing)

    N,Nc = Int(N),Int(Nc)
    0 <= Nc <= N || throw(ArgumentError("expected 0 <= Nc <= N"))
    M = 2*Nc+1
    qsqr,w = if isnothing(modes)
        ind0 = N+1
        orders = CuArray(collect(Int32(-N):Int32(N)))
        kx0, step = n1*sin(θ), λ/p
        kx = @. kx0 - orders*step
        kx_2a = kx.^2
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
    # A single point uses the same device kernels and pivoted solve as a scan.
    dr,dt = propagate_te_scan(p,f,d,nr,ng,n1,n2,[λ],[θ],N,Nc,
                              reshape(qsqr,M,1),reshape(w,M,M,1))
    return vec(dr),vec(dt)
end

Base.include(@__MODULE__, joinpath(@__DIR__, "experimental", "tm_scan.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "common", "device_grid.jl"))

#=
function modes_TE(p::Float32, f::Float32, nr::Float32, ng::Float32, 
    n1::Float32, n2::Float32, λ::Float32, θ::Float32, O1::Int32, O2::Int32)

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
=#
