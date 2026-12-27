# julia --project=. --threads=auto benchmarks/cpu_grid3961.jl BASE_ROOT old|new CACHE_DIR
using LinearAlgebra, Random
length(ARGS)==3 || error("expected baseline root, old|new and a private temporary directory")
const OLD=ARGS[2]=="old"
ARGS[2] in ("old","new") || error("expected old or new")
const ROOT=OLD ? abspath(ARGS[1]) : dirname(@__DIR__)
Base.include(Main,joinpath(ROOT,Sys.isapple() ? "apple/accelerate.jl" : "cpu/mkl.jl"))
const API=Sys.isapple() ? RCWA_Appl : RCWA_MKL
const OUT=mkpath(joinpath(@__DIR__,Sys.isapple() ? "results_appl3961" : "results_mkl3961"))
const CACHE=mkpath(abspath(ARGS[3]))
function solve(pol,np,nd,workers)
    ps,ds=604:0.1:1000,304:0.1:700
    fn=pol==:TE ? API.rcwa_TE_grid : API.rcwa_TM_grid
    options=workers==0 ? (;) : (;workers)
    fn(ps[1:np],ds[1:nd],.3,1.457,1.,1.,1.457,632.8,40;
       incidence=:littrow,Nc=3,orders=-2:2,eigensolver=:cpu,batch_size=8192,options...)
end

# Use less than 10 MiB for verification, regardless of grid size.
function checkresult(x,file,save)
    @assert size(x)==(3961,3961,5)
    if save
        open(io->write(io,x),file,"w")
        return 0.0
    end
    open(file,"r") do io
        work=Vector{Float64}(undef,1024^2)
        delta=0.
        for i in 1:length(work):length(x)
            b=view(work,1:min(length(work),length(x)-i+1))
            read!(io,b)
            @inbounds for j in eachindex(b)
                delta=max(delta,abs(x[i+j-1]-b[j]))
            end
        end
        @assert eof(io)
        delta
    end
end
function trial(io,pol,name,w,rep)
    GC.gc(true)
    # macOS caches files in reclaimable pages excluded by free_memory().
    available = Sys.free_memory()
    if Sys.isapple() && available < 2^31
        pressure = read(`memory_pressure -Q`,String)
        percent = parse(Int,only(match(r"free percentage: (\d+)%",pressure).captures))
        available = Sys.total_memory()*percent÷100
    end
    available >= 2^31 || error("insufficient free memory for grid")
    m=@timed solve(pol,3961,3961,w)
    save=OLD && name==:default && rep==1
    dr,dt=map((x,s)->checkresult(x,joinpath(CACHE,"$(pol)_$s.bin"),save),m.value,("R","T"))
    @assert max(dr,dt)<1e-10
    line=join((ARGS[2],pol,name,w,Threads.nthreads(),BLAS.get_num_threads(),rep,
               m.time,m.bytes,m.gctime,dr,dt),",")
    println(io,line);flush(io);println(line);flush(stdout)
    nothing
end
function main()
    initial=BLAS.get_num_threads()
    threads=Threads.nthreads()
    rng=MersenneTwister(3961)
    open(joinpath(OUT,ARGS[2]*".csv"),"w") do io
        println(io,"version,pol,case,workers_arg_zero_is_default,pool,blas,round,seconds,allocated_bytes,gc_seconds,DR_delta,DT_delta")
        for pol in (:TE,:TM)
            BLAS.set_num_threads(initial)
            for w in (0,1,threads)
                solve(pol,64,64,w)
            end
            trial(io,pol,:default,0,1)
            if !OLD
                for i in 2:3
                    trial(io,pol,:default,0,i)
                end
            end
            BLAS.set_num_threads(1)
            for i in 1:3, w in shuffle(rng,OLD ? [threads] : [threads,0])
                trial(io,pol,w==0 ? :auto_blas1 : :parallel,w,i)
            end
            trial(io,pol,:serial,1,1)
        end
    end
end
abspath(PROGRAM_FILE)==(@__FILE__) && main()
