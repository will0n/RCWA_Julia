using Pkg
# Copy the freshly resolved environments for independent follow-up processes.
const cache=abspath(only(ARGS))
const out=get(ENV,"PACKAGE_RESULTS",joinpath(@__DIR__,"results_apple_package"))
mkpath(out)
ENV["JULIA_PKG_PRECOMPILE_AUTO"]="0"
function record(f,name)
    t=@elapsed f()
    open(io->println(io,"$name,$t"),joinpath(out,"install.csv"),"a")
    println(name," ",t);flush(stdout)
end
function snapshot(name)
    dst=mkpath(joinpath(cache,name))
    for file in ("Project.toml","Manifest.toml")
        cp(joinpath(dirname(Base.active_project()),file),joinpath(dst,file);force=true)
    end
end
Pkg.activate(;temp=true)
write(joinpath(out,"install.csv"),"stage,seconds\n")
record("github") do
    Pkg.add(url="https://github.com/will0n/SimpleRCWA1D.jl.git",rev="codex/offline-nc-calibration")
end
record(()->Pkg.precompile(),"core_precompile")
record(()->(@eval using SimpleRCWA1D),"core_load")
@show pkgversion(SimpleRCWA1D)
@assert pkgversion(SimpleRCWA1D)==v"1.2.1"
snapshot("core")
record(()->Pkg.test("SimpleRCWA1D"),"pkg_test")
record(()->Pkg.add(["AppleAccelerate","Metal"]),"optional_add")
record(()->Pkg.precompile(),"extensions_precompile")
record(()->(@eval using AppleAccelerate, Metal, SimpleRCWA1D),"extensions_load")
@assert backend(:apple)===RCWA_Appl._solver() && backend(:metal)===RCWA_Metal._solver()
snapshot("remote")
Pkg.activate(;temp=true)
record(()->Pkg.develop(path=dirname(@__DIR__)),"develop")
Pkg.add(["AppleAccelerate","Metal"])
record(()->Pkg.precompile(),"dev_precompile")
snapshot("dev")
