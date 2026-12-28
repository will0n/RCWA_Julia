# CUDA TE matrix fixture for eigenpair regression tests.
function te_input(N=40; f=.37f0, nr=1.65f0, ng=1.1f0, theta=.11f0, wavelength=.71f0)
    coeff = [nr^2*f+ng^2*(1-f); [(nr^2-ng^2)*sinc(f*i)*f for i=1:2N]]
    E = cuda_toeplitz(coeff,coeff)
    orders = CuArray(collect(Int32(-N):Int32(N)))
    kx = @. sin(theta)-orders*wavelength
    A = Diagonal(kx.^2)-E
    return A,Array(A)
end

# Reconstruct all rows in tiles for the independent residual checks.
function full_vectors(A;k=size(A,1))
    n = size(A,1)
    V = zeros(Float64,n,k)
    values = zeros(Float64,k)
    sweeps = 0
    for firstrow in 1:19:n
        rows = firstrow:min(firstrow+18,n)
        ws = JacobiWorkspace(n,k,rows)
        jacobi!(ws,A)
        sweeps = max(sweeps,check_convergence(ws))
        values .= Array(ws.values)
        V[rows,:] .= Array(ws.vectors)
    end
    return values,V,sweeps
end
