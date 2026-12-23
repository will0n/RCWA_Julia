# Apply P or solve L*L'*EW=W for all columns, without a GPU matrix inverse.
function _metal_tm_field!(EW,field,W,::Val{LI}) where LI
    z = Int(thread_position_in_grid_1d())
    k = size(W,1)
    if LI
        if z <= length(W)
            i,j = (z-1)%k+1,(z-1)÷k+1
            v = 0f0
            @inbounds for l in 1:k
                v = muladd(field[i,l],W[l,j],v)
            end
            @inbounds EW[z] = v
        end
    elseif z <= length(W)÷k
        @inbounds for i in 1:k
            v = W[i,z]
            for l in 1:i-1
                v -= field[i,l]*EW[l,z]
            end
            EW[i,z] = v/field[i,i]
        end
        @inbounds for i in k:-1:1
            v = EW[i,z]
            for l in i+1:k
                v -= field[l,i]*EW[l,z]
            end
            EW[i,z] = v/field[i,i]
        end
    end
    return
end

"Return (q², W, EW) on Metal, with physical Fourier rows selected after rotation."
function tm_scan_modes(p,f,nr,ng,n1,waves,angles,N::Integer,Nc::Integer;
                       backend=:cpu,factorization=:li,workers=1)
    (;geom,params,rows,n,k,batch) = _tm_setup(p,f,nr,ng,n1,waves,angles,N,Nc,
                                             backend,factorization,workers)
    vals,W = if backend === :cpu
        map(_device,_tm_cpu_modes(geom,params,rows,Int(workers)))
    else
        # Metal has no Float64 arithmetic. Round only after the cancellation
        # in the quadratic expansion, then diagonalize the batch on device.
        H = Array{Float32}(undef,n,n,batch)
        @inbounds for b in 1:batch
            a,h = params[1,b],params[2,b]
            for j in 1:n, i in 1:j
                H[i,j,b] = H[j,i,b] = Float32(_tm_entry(geom.coeff,i,j,a*a,a*h,h*h))
            end
        end
        _metal_eigen(_device(H),k,rows;transform=_device(geom.S))
    end
    EW = similar(W)
    li = factorization === :li
    count = li ? length(W) : k*batch
    @metal threads=128 groups=cld(count,128) _metal_tm_field!(
        reshape(EW,k,:),_device(geom.field),reshape(W,k,:),Val(li))
    return vals,W,EW
end

function fast_rcwa_TM_scan(p,f,d,nr,ng,n1,n2,waves,angles,N::Integer,Nc::Integer;
                           backend=:cpu,factorization=:li,workers=1)
    isfinite(n2) && n2 > 0 || throw(ArgumentError("expected positive output index"))
    modes = tm_scan_modes(p,f,nr,ng,n1,waves,angles,N,Nc;backend,factorization,workers)
    _propagate_scan(p,d,n1,n2,waves,angles,N,Nc,modes...)
end

function fast_rcwa_TM(p::Float32,f::Float32,d::Float32,nr::Float32,ng::Float32,
                      n1::Float32,n2::Float32,waves::AbstractVector{Float32},
                      angles::AbstractVector{Float32},N::Integer,Nc::Integer;
                      eigensolver=:cpu,kwargs...)
    fast_rcwa_TM_scan(p,f,d,nr,ng,n1,n2,waves,angles,N,Nc;backend=eigensolver,kwargs...)
end

function fast_rcwa_TM(p::Float32,f::Float32,d::Float32,nr::Float32,ng::Float32,
                      n1::Float32,n2::Float32,wave::Float32,angle::Float32,
                      N::Integer,Nc::Integer;kwargs...)
    r,t = fast_rcwa_TM(p,f,d,nr,ng,n1,n2,[wave],[angle],N,Nc;kwargs...)
    return vec(r),vec(t)
end
