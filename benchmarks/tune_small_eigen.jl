include(joinpath(@__DIR__,"small_eigen.jl"))
A,C = te_input()
for threads in (128,256)
    ws = JacobiWorkspace(81,19,32:50;threads=threads)
    kernel = @cuda launch=false SmallTEEigen.jacobi_kernel!(ws.values,ws.vectors,ws.info,A,
        ws.firstrow,1f-7,Int32(30),Val(81),Val(19))
    println("threads=",threads," registers=",CUDA.registers(kernel)," memory=",CUDA.memory(kernel))
    for _ in 1:10
        jacobi!(ws,A)
    end
    CUDA.synchronize()
    times = [CUDA.@elapsed(jacobi!(ws,A)) for _ in 1:21]
    println("event median us=",median(times)*1e6," info=",Array(ws.info))
end
