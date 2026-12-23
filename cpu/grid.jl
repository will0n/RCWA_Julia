const _GRID_FLOAT = Float64
Base.include(@__MODULE__, joinpath(@__DIR__, "..", "common", "grid.jl"))

function _grid_backend(ps,ds,f,nr,ng,n1,n2,λ,angles,N,Nc,orders,workers,
                       tm,factorization,eigensolver,batch_size)
    eigensolver === :cpu || throw(ArgumentError("CPU grids require eigensolver=:cpu"))
    _grid_cpu(ps,ds,f,nr,ng,n1,n2,λ,angles,N,Nc,orders,workers,tm,factorization)
end

# Shared CPU period × depth grid. The caller validates the physical inputs,
# order selection, worker count and factorization.
function _grid_cpu_chunk!(DR,DT,points,periods,depths,f,nr,ng,n1,n2,wave,
                          angles,N,Nc,orders,::Val{TM},factorization,Ete) where {TM}
    n, k = 2N+1, 2Nc+1
    rows = (N+1-Nc):(N+1+Nc)
    # Each task owns these buffers. The factorization overwrites system and
    # the solve overwrites rhs, so both are filled again at each depth.
    system = Matrix{ComplexF64}(undef,2k,2k)
    rhs = Vector{ComplexF64}(undef,2k)
    x = Vector{ComplexF64}(undef,k)
    for ip in points
        p,theta = periods[ip],angles[ip]
        if TM
            vals,W,L,P,kx = _cpu_tm_modes(p,f,nr,ng,n1,wave,theta,-N:N,rows,factorization)
            if factorization === :li
                EW = P[rows,rows]*W
            else
                Lc = LowerTriangular(L[1:k,1:k])
                EW = Lc' \ (Lc \ W)
            end
        else
            kxall = n1*sin(theta) .- collect(-N:N)*(wave/p)
            A = Matrix(Diagonal(kxall.^2)-Ete)
            F = k == n ? eigen!(Symmetric(A)) : eigen!(Symmetric(A),1:k)
            vals, W = F.values, F.vectors[rows,:]
            kx = kxall[rows]
            EW = W
        end
        q = sqrt.(complex.(vals))
        y1 = sqrt_m.(n1^2 .- kx.^2) ./ (TM ? n1^2 : 1.0)
        y2 = sqrt_m.(n2^2 .- kx.^2) ./ (TM ? n2^2 : 1.0)
        nc = TM ? cos(theta)/n1 : n1*cos(theta)
        A = (im .* y1) .* W
        B = (im .* y2) .* W
        V = EW .* transpose(q)
        m11,m12,m21,m22 = A+V,A-V,B-V,B+V
        rhs0 = im*(nc+y1[Nc+1])
        for id in eachindex(depths)
            x .= exp.((-2pi*depths[id]/wave) .* q)
            @views begin
                system[1:k,1:k] .= m11
                system[1:k,k+1:2k] .= m12 .* transpose(x)
                system[k+1:2k,1:k] .= m21 .* transpose(x)
                system[k+1:2k,k+1:2k] .= m22
            end
            fill!(rhs,0)
            rhs[Nc+1] = rhs0
            ldiv!(lu!(system),rhs)
            for (io,order) in enumerate(orders)
                row = order+Nc+1
                r,t = zero(ComplexF64),zero(ComplexF64)
                for j in 1:k
                    a,b = rhs[j],rhs[k+j]
                    r += W[row,j]*(a+x[j]*b)
                    t += W[row,j]*(x[j]*a+b)
                end
                DR[ip,id,io] = abs2(r-(order==0))*real(y1[row])/nc
                DT[ip,id,io] = abs2(t)*real(y2[row])/nc
                isfinite(DR[ip,id,io]) && isfinite(DT[ip,id,io]) ||
                    error("nonfinite grid propagation at period $ip, depth $id")
            end
        end
    end
    return nothing
end

function _grid_cpu(periods::Vector{T},depths::Vector{T},f::T,nr::T,ng::T,
                   n1::T,n2::T,wave::T,angles::Vector{T},N::Int,Nc::Int,
                   orders::Vector{Int},workers::Int,::Val{TM},factorization) where {T,TM}
    DR = Array{Float64}(undef,length(periods),length(depths),length(orders))
    DT = similar(DR)
    Ete = TM ? nothing : _tm_convolution(nr^2,ng^2,f,2N+1)
    args = (periods,depths,f,nr,ng,n1,n2,wave,angles,N,Nc,orders,Val(TM),factorization,Ete)
    tasks = min(workers,length(periods))
    if tasks == 1
        _grid_cpu_chunk!(DR,DT,eachindex(periods),args...)
    else
        @sync for task in 1:tasks
            points = (fld((task-1)*length(periods),tasks)+1):fld(task*length(periods),tasks)
            let chunk = points
                Threads.@spawn _grid_cpu_chunk!(DR,DT,chunk,args...)
            end
        end
    end
    return DR,DT
end
