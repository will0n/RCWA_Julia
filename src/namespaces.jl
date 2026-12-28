# Each extension adds a zero-argument method returning its constant solver
# module. Forward arguments and results without conversion.
module RCWA_MKL end
module RCWA_CUDA end
module RCWA_Appl end
module RCWA_Metal end

let shared = (:rcwa_TE, :rcwa_TM, :fast_rcwa_TE, :fast_rcwa_TM,
              :rcwa_TE_grid, :rcwa_TM_grid, :modes_TE, :modes_TM, :sqrt_m),
    scans = (:fast_rcwa_TE_scan, :fast_rcwa_TM_scan, :te_scan_matrices,
             :te_scan_modes, :tm_scan_modes, :propagate_te_scan)
    for (ns, packages, extra) in (
        (RCWA_MKL, "MKL", (:xcorr_centered,)),
        (RCWA_Appl, "AppleAccelerate", (:xcorr_centered,)),
        (RCWA_CUDA, "MKL, CUDA", (scans..., :cuda_toeplitz)),
        (RCWA_Metal, "AppleAccelerate, Metal", (scans..., :xcorr_centered)))
        message = "Load $ns dependencies first with using $packages"
        @eval ns _solver(args...) = throw(ArgumentError($message))
        for fn in (shared..., extra...)
            @eval ns begin
                export $fn
                @inline $fn(args...; kwargs...) = getfield(_solver(), $(QuoteNode(fn)))(args...; kwargs...)
            end
        end
    end
end
