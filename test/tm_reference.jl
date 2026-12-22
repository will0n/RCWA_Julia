using LinearAlgebra

# Independent Float64 reference. All operators are assembled in the full
# physical Fourier basis before restricting the returned mode rows.
function tm_reference_modes(args; Nc, factorization=:li)
    p,f,d,nr,ng,n1,n2,wavelength,theta = Float64.(args[1:9])
    N, nc = Int(args[10]), Int(Nc)
    N >= 0 && 0 <= nc <= N || throw(ArgumentError("invalid orders"))
    all(isfinite, (p,f,d,nr,ng,n1,n2,wavelength,theta)) &&
        p > 0 && wavelength > 0 && min(nr,ng,n1,n2) > 0 ||
        throw(ArgumentError("expected finite positive real indices and lengths"))
    n = 2N+1
    function toe(a,b)
        coeff = [a*f+b*(1-f); [(a-b)*sinc(f*i)*f for i in 1:2N]]
        [coeff[abs(i-j)+1] for i in 1:n, j in 1:n]
    end
    E, P = toe(nr^2,ng^2), toe(inv(nr^2),inv(ng^2))
    K = Diagonal(n1*sin(theta) .- collect(-N:N)*(wavelength/p))
    A = if factorization == :strict
        E*(K*(E\K)-I)
    elseif factorization == :li
        P\(K*(E\K)-I)
    elseif factorization == :direct_p
        E*(K*P*K-I)
    else
        throw(ArgumentError("unknown TM factorization"))
    end
    F = eigen(Matrix(A))
    maximum(abs,imag.(F.values)) < 1e-8 ||
        error("unexpected complex spectrum in real TM reference")
    order = sortperm(real.(F.values))[1:2nc+1]
    vals = real.(F.values[order])
    rows = (N+1-nc):(N+1+nc)
    W = real.(F.vectors[rows,order])
    Ec, Pc = E[rows,rows], P[rows,rows]
    EW = factorization == :li ? Pc*W : Ec\W
    return vals,W,EW
end

function tm_reference(args; Nc, factorization=:li)
    p,f,d,nr,ng,n1,n2,wavelength,theta = Float64.(args[1:9])
    N, nc = Int(args[10]), Int(Nc)
    vals,W,EW = tm_reference_modes(args;Nc=nc,factorization=factorization)
    k = 2nc+1
    q = sqrt.(complex.(vals))
    V = EW*Diagonal(q)
    X = Diagonal(exp.(-2pi/wavelength*d .* q))
    kx = (n1*sin(theta) .- collect(-N:N)*(wavelength/p))[(N+1-nc):(N+1+nc)]
    outgoing(x) = x >= 0 ? complex(sqrt(x)) : -sqrt(complex(x))
    y1 = outgoing.(n1^2 .- kx.^2)./n1^2
    y2 = outgoing.(n2^2 .- kx.^2)./n2^2
    a,b = im*Diagonal(y1)*W, im*Diagonal(y2)*W
    system = [a+V (a-V)*X; (b-V)*X b+V]
    rhs = zeros(ComplexF64,2k)
    rhs[nc+1] = im*(cos(theta)/n1+y1[nc+1])
    solution = system\rhs
    incident = zeros(ComplexF64,k)
    incident[nc+1] = 1
    vt = [W*X W]*solution
    vr = [W W*X]*solution-incident
    return abs2.(vr).*real.(y1.*(n1/cos(theta))),
           abs2.(vt).*real.(y2.*(n1/cos(theta)))
end
