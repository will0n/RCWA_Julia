# Replay frozen choices on the integer engineering grid without refitting.
include("../tools/calibrate_Nc.jl")
include("../tools/calibrate_cuda.jl")
using .NCCalibration, .NCCUDA, LinearAlgebra
BLAS.set_num_threads(1)
dir=joinpath(@__DIR__,"results_offline_nc")
models=[load_calibration(joinpath(dir,m*".toml")) for m in ("quick","standard","strict")]
open(joinpath(dir,"integer.csv"),"w") do io
    println(io,"pol,policy,mean_nc,worst,failures,ms,t1,t2,t3,t4,t5")
    for pol in ("TE","TM")
        plans=[[40]]
        for model in models
            r=model["results"][pol]
            for key in ("uniform","selected")
                haskey(r,key) && push!(plans,r[key])
            end
        end
        unique!(plans)
        c=models[1]["config"]
        stats=NCCUDA.assess(c,pol,collect(604.:1000.),collect(304.:700.),plans,5)
        for (p,s) in zip(plans,stats)
            println(io,join((pol,join(p,":"),s.mean_nc,s.worst,s.failures,s.ms,s.times...),","))
        end
        flush(io)
    end
end

# Measure a fresh quick calibration after compiling the same pipeline once.
function repeat_quick()
    file=joinpath(dir,"warm_physical.toml")
    t=@elapsed begin
        a=calibrate_Nc(periods=(604.,1000.),depths=(304.,700.),f=0.3,
            nr=1.457,ng=1.,n1=1.,n2=1.457,λ=632.8,mode=:quick,tol=1e-4,N=40)
        save_calibration(file,a)
        model=tune_cuda(load_calibration(file))
        save_calibration(joinpath(dir,"warm.toml"),model)
    end
    t
end
repeat_quick()
warm_seconds=repeat_quick()
write(joinpath(dir,"warm_wall.csv"),"mode,seconds\nquick,$warm_seconds\n")
