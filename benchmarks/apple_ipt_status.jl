# Inspect acceptance outside timed calls with the same TE matrices as apple_layout.jl.
using Metal, Test
include("../rcwa_metal.jl")
Metal.functional() || error("Metal required")
@testset "Metal IPT status for layout cases" begin
    for (nc,n) in ((1,1),(5,1),(9,1),(5,128))
        waves = n == 1 ? [.71f0] : Float32.(range(.68,.74;length=n))
        A = RCWA_Metal.te_scan_matrices(1f0,.37f0,1.65f0,1.1f0,1f0,waves,fill(.11f0,n),40)
        _,_,flags = RCWA_Metal._metal_eigen(A,2nc+1,41-nc:41+nc;ipt=true,return_status=true)
        accepted = count(==(0),flags)
        jacobi = count(==(1),flags)
        @test accepted + jacobi == n
        println("N=40 Nc=$nc points=$n IPT=$accepted GPU_Jacobi=$jacobi")
    end
end
