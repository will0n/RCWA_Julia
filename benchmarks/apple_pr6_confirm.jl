# Independent repeats for the largest slowdowns and the 15/15 control.
Random.seed!(rng,606)
function confirm()
    for (p,n,c) in ((:TE,10,2),(:TM,10,3),(:TE,10,5),(:TE,15,2),(:TE,25,3),
                    (:TE,15,15),(:TM,15,15))
        empty!(jobs)
        addpair(mod->grid(mod,:amt,p,n,c),:amt)
        record("grid,$p,$n,$c,$(factor(p))",31)
    end
    args=(600.,.5,500.,1.457,1.,1.,1.457,632.8,asin(632.8/1200),15)
    empty!(jobs)
    addpair(:a64) do mod
        ()->mod.RCWA_Appl.rcwa_TM(args...;factorization=:strict)
    end
    record("full,TM,15,15,strict",101)
    a=New.RCWA_Appl
    g=New.RCWA_Metal
    x=(Float32.(args[1:9])...,15)
    @testset "Apple solver scope and defaults" begin
        @test a.rcwa_TM(args...)==a.rcwa_TM(args...;factorization=:legacy)
        @test a.rcwa_TE(args...)==a.rcwa_TE(args...;eigensolver=:cpu)
        @test_throws ArgumentError a.fast_rcwa_TE(args...,3;eigensolver=:ipt)
        @test_throws ArgumentError g.fast_rcwa_TE(x...,3;eigensolver=:auto)
        @test_throws ArgumentError g.fast_rcwa_TM(x...,3;eigensolver=:ipt)
        @test_throws ArgumentError g.rcwa_TE(x...;eigensolver=:ipt)
        @test map(Array,g.rcwa_TM(x...))==map(Array,g.rcwa_TM(x...;factorization=:li))
        @test_throws ArgumentError g.rcwa_TE_grid(PS,DS,.3,1.457,1,1,1.457,632.8,15;
                                                incidence=:littrow,eigensolver=:auto)
    end
end
confirm()
