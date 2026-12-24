# Auxiliary comparison only: Julia 1.12 concatenation of GPU diagonals
# requires scalar access inside the external package.
include("external_rcwa.jl")
BLAS.set_num_threads(1)
CUDA.allowscalar(false)
for N in (15,40), tm in (false,true)
    a = (600.,.5,500.,1.457,1.,1.,1.457,632.8,asin(632.8/1200),N)
    for fn in (R.etm_reftra,R.srcwa_reftra)
        f() = CUDA.@allowscalar external(a,tm,true,fn)
        r = f()
        CUDA.synchronize()
        times = [@elapsed(begin f(); CUDA.synchronize() end) for _ in 1:5]
        println((N,tm,fn,r,median(times)*1000))
        flush(stdout)
    end
end
