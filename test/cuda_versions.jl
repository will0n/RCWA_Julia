# Run from the repository root with julia --startup-file=no test/cuda_versions.jl
using Pkg, TOML

function check_version(version)
    mktempdir() do env
        project = TOML.parsefile(joinpath(@__DIR__, "..", "windows", "Project.toml"))
        # The comparison package requires CUDA 5. It is not used by the solvers.
        if VersionNumber(version).major >= 6
            delete!(project["deps"], "RigorousCoupledWaveAnalysis")
            delete!(project["compat"], "RigorousCoupledWaveAnalysis")
        end
        open(io -> TOML.print(io, project), joinpath(env, "Project.toml"), "w")
        # Resolve the repository constraints without changing an existing environment.
        cmd = Base.julia_cmd()
        setup = "using Pkg; Pkg.add(PackageSpec(name=\"CUDA\",version=VersionNumber(only(ARGS))))"
        run(`$cmd --startup-file=no --project=$env -e $setup $version`)
        suite = joinpath(@__DIR__, "cuda_compat.jl")
        run(`$cmd --startup-file=no --threads=16 --project=$env $suite $version`)
    end
end

for version in ("5.11.3", "6.3.1")
    check_version(version)
end
