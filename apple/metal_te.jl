function _metal_te_matrix!(A,coeff,params)
    z = Int(thread_position_in_grid_1d())
    if z <= length(A)
        n = size(A,1)
        i,j,b = (z-1)%n+1,((z-1)÷n)%n+1,(z-1)÷(n*n)+1
        @inbounds begin
            a = -coeff[abs(i-j)+1]
            if i == j
                kx = muladd(Float32(n÷2+1-i),params[2,b],params[1,b])
                a += kx*kx
            end
            A[z] = a
        end
    end
    return
end

function te_scan_matrices(p,f,nr,ng,n1,waves,angles,N::Integer)
    _check_scan(waves,angles,N,0)
    Base.require_one_based_indexing(waves,angles)
    n = 2Int(N)+1
    coeff = [nr^2*f+ng^2*(1-f); [(nr^2-ng^2)*sinc(f*i)*f for i in 1:n-1]]
    params = Matrix{Float32}(undef,2,length(waves))
    for b in 1:length(waves)
        params[1,b] = n1*sin(angles[b])
        params[2,b] = waves[b]/p
    end
    A = MtlArray{Float32}(undef,n,n,length(waves))
    @metal threads=128 groups=cld(length(A),128) _metal_te_matrix!(
        A,_device(coeff),_device(params))
    return A
end

# Only the N=40 grid showed a consistent gain from the larger IPT block.
# Keep the legacy scan and single-point dispatch independent.
function _grid_te_modes(A::MtlArray{Float32,3},Nc,backend,workers)
    if backend === :ipt && size(A,1)==81
        return _metal_eigen(A,2Nc+1,41-Nc:41+Nc;ipt=true,adaptive=true)
    end
    te_scan_modes(A,Nc;backend,workers)
end

function te_scan_modes(A::MtlArray{Float32,3},Nc::Integer;backend=:cpu,workers=1)
    n,m,batch = size(A)
    n == m && isodd(n) && batch > 0 || throw(DimensionMismatch("expected odd square matrices"))
    0 <= Nc <= n÷2 || throw(ArgumentError("invalid truncation"))
    k,center = 2Int(Nc)+1,n÷2+1
    rows = (center-Nc):(center+Nc)
    if backend === :cpu
        return map(_device,CPUScan.cpu_scan(Array(A),k,rows;workers))
    elseif backend === :jacobi || backend === :ipt
        return _metal_eigen(A,k,rows;ipt=backend === :ipt)
    end
    throw(ArgumentError("unknown TE eigensolver $backend"))
end

"Paired TE scan. Supply (q², W) as modes to reuse the eigensolve across depths."
function fast_rcwa_TE_scan(p,f,d,nr,ng,n1,n2,waves,angles,N::Integer,Nc::Integer;
                           backend=:cpu,workers=1,modes=nothing)
    _check_scan(waves,angles,N,Nc,workers)
    if isnothing(modes)
        A = te_scan_matrices(p,f,nr,ng,n1,waves,angles,N)
        modes = te_scan_modes(A,Nc;backend,workers)
    end
    return propagate_te_scan(p,f,d,nr,ng,n1,n2,waves,angles,N,Nc,modes...)
end

function fast_rcwa_TE(p::Float32,f::Float32,d::Float32,nr::Float32,ng::Float32,
                      n1::Float32,n2::Float32,waves::AbstractVector{Float32},
                      angles::AbstractVector{Float32},N::Integer,Nc::Integer;
                      eigensolver=:cpu,kwargs...)
    fast_rcwa_TE_scan(p,f,d,nr,ng,n1,n2,waves,angles,N,Nc;backend=eigensolver,kwargs...)
end

function fast_rcwa_TE(p::Float32,f::Float32,d::Float32,nr::Float32,ng::Float32,
                      n1::Float32,n2::Float32,wave::Float32,angle::Float32,
                      N::Integer,Nc::Integer;eigensolver=:cpu,modes=nothing,workers=1)
    waves,angles = [wave],[angle]
    _check_scan(waves,angles,N,Nc,workers)
    k = 2Int(Nc)+1
    if isnothing(modes) && !(eigensolver isa Symbol)
        A = te_scan_matrices(p,f,nr,ng,n1,waves,angles,N)
        modes = eigensolver(reshape(A,2N+1,2N+1),k,(N+1-Nc):(N+1+Nc))
    end
    if !isnothing(modes)
        length(modes[1]) == k && size(modes[2]) == (k,k) ||
            throw(DimensionMismatch("invalid single-point TE modes"))
        modes = reshape(modes[1],k,1),reshape(modes[2],k,k,1)
    end
    r,t = fast_rcwa_TE_scan(p,f,d,nr,ng,n1,n2,waves,angles,N,Nc;
                            backend=eigensolver,modes,workers)
    return vec(r),vec(t)
end
