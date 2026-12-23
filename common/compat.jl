# The first backend owns an unqualified name. Never replace another module's
# function or a binding supplied by the caller. Repeated includes are harmless.
if !isdefined(@__MODULE__, :_rcwa_compat!)
    function _rcwa_compat!(scope::Module, backend::Module)
        # Helpers used by older scan scripts and benchmark modules.
        helpers = (:CUDA, :Metal, :MKL, :AppleAccelerate, :LinearAlgebra, :BLAS,
                   :CuArray, :CuMatrix, :CuVector, :MtlArray, :CPUScan,
                   :SmallTEEigen, :MetalEigen, :ApplScalar, :_metal_eigen,
                   :_appl_scan, :_appl_modes!, :_refinement, :_te_cpu_modes,
                   :_te_modes, :te_lu_solve_kernel!)
        for name in (names(backend)..., helpers...)
            isdefined(scope,name) && continue
            isdefined(backend,name) || continue
            Core.eval(scope, :(const $name = $(getfield(backend,name))))
        end
        return backend
    end
end
