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
