started=time()
include("../tools/calibrate_Nc.jl")
include("../tools/calibrate_cuda.jl")
using .NCCalibration, .NCCUDA, LinearAlgebra
BLAS.set_num_threads(1)
dir=mkpath(joinpath(@__DIR__,"results_offline_nc"))
function bench(mode)
    start=time()
    path=joinpath(dir,string(mode))
    physical=@elapsed begin
        a=calibrate_Nc(periods=(604.,1000.),depths=(304.,700.),f=0.3,
            nr=1.457,ng=1.,n1=1.,n2=1.457,λ=632.8,mode=mode,tol=1e-4,N=40)
        save_calibration(path*"_physical.toml",a)
    end
    println(mode," physics ",physical);flush(stdout)
    model=tune_cuda(load_calibration(path*"_physical.toml"))
    model["physics_seconds"]=physical
    save_calibration(path*".toml",model)
    elapsed=time()-start
    println(mode," total ",elapsed);flush(stdout)
    for pol in ("TE","TM")
        r=model["results"][pol]
        r["validated"] && @assert predict_Nc(load_calibration(path*".toml"),Symbol(pol),604.,304.)==first(r["selected"])
    end
    elapsed
end
for mode in (isempty(ARGS) ? [:quick,:standard,:strict] : Symbol.(ARGS))
    elapsed=bench(mode)
    open(joinpath(dir,string(mode)*"_wall.csv"),"w") do io
        println(io,"mode,seconds,cumulative_from_script_start")
        println(io,join((mode,elapsed,time()-started),","))
    end
end
