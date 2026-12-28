# Offline physical calibration. Each candidate is evaluated against the
# Float64, same-N full-mode reference on the same stratified grid.
function band(p,b,c)
    lo,hi = c["periods"]
    clamp(1 + floor(Int,(p-lo)*b/(hi-lo)),1,b)
end

function physics_axes(c, side, seed)
    rng = MersenneTwister(seed)
    p0,p1 = c["periods"]
    d0,d1 = c["depths"]
    ps = [p0+(p1-p0)*(i+rand(rng))/side for i in 0:side-1]
    ds = [d0+(d1-d0)*(i+rand(rng))/side for i in 0:side-1]
    ps,ds
end

function physics_grid(c, pol, ps, ds, nc, k)
    fn = pol == "TE" ? RCWA_MKL.rcwa_TE_grid : RCWA_MKL.rcwa_TM_grid
    args = (ps,ds,c["f"],c["nr"],c["ng"],c["n1"],c["n2"],c["lambda"],c["N"])
    kw = pol == "TM" ? (;factorization=:li) : (;)
    fn(args...;incidence=:littrow,Nc=nc,orders=-k:k,kw...)
end

# Compare all potentially propagating exterior orders over the sampled
# periods, plus requested orders. Missing orders are treated as zero.
function physics_error(ref, result, kref, k)
    dr,dt = ref
    r,t = result
    err = zeros(Float64,size(dr,1),size(dr,2))
    for m in -kref:kref
        a,b = view(dr,:,:,m+kref+1),view(dt,:,:,m+kref+1)
        if abs(m) <= k
            x,y = view(r,:,:,m+k+1),view(t,:,:,m+k+1)
            err .= max.(err,abs.(a.-x),abs.(b.-y))
        else
            err .= max.(err,abs.(a),abs.(b))
        end
    end
    err
end

function physics(c::Dict)
    N = Int(c["N"])
    side = Dict("quick"=>16,"standard"=>32,"strict"=>64)[c["mode"]]
    ps,ds = physics_axes(c,side,c["seed"])
    # For positive Littrow, kx0 = lambda/(2p). Bound both exterior
    # light cones conservatively over all periods in the requested interval.
    pmax = maximum(c["periods"])
    kref = max(maximum(abs,Int.(c["orders"])),
               floor(Int, pmax*max(c["n1"],c["n2"])/c["lambda"] + 0.5))
    kref <= N || throw(ArgumentError("N does not cover requested and propagating orders"))
    candidates = sort!(unique([0; collect(1:min(N,15)); filter(k->k<=N,[19,25,30,32]); N]))
    out = Dict{String,Vector{Vector{Int}}}()
    budget = c["tol"]*c["safety"]
    for pol in c["pols"]
        ref = physics_grid(c,pol,ps,ds,N,kref)
        errors = Dict{Int,Matrix{Float64}}()
        for k in candidates
            if k == N
                errors[k] = zeros(length(ps),length(ds))
            else
                r = physics_grid(c,pol,ps,ds,k,min(k,kref))
                errors[k] = physics_error(ref,r,kref,min(k,kref))
            end
        end
        plans = Vector{Int}[]
        for b in (1,4,8,16)
            plan = Int[]
            for j in 1:b
                ids = findall(p->band(p,b,c)==j,ps)
                isempty(ids) && throw(ArgumentError("empty period band"))
                # Preserve requested output shape in every candidate.
                feasible = filter(k->k>=kref &&
                    maximum(view(errors[k],ids,:)) <= budget,candidates)
                isempty(feasible) && throw(ArgumentError("no feasible Nc"))
                push!(plan,first(feasible))
            end
            push!(plans,plan)
            if b == 1
                next = findfirst(k->k>plan[1] && maximum(errors[k])<=budget,candidates)
                isnothing(next) || push!(plans,[candidates[next]])
            end
        end
        push!(plans,[N])
        out[pol] = unique(plans)
    end
    out
end
