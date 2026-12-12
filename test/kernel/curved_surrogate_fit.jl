@testset "Float64 curvature-aware fit" begin
    DB = _SurrogateTestBIE
    for kind in (Val(:skew), Val(:small_sphere), Val(:torus), Val(:cylinder4))
        P = _review_panel(DB, kind, 8; float_only = true)
        g = DB._fit_curved_surrogate(P; method = :hessian)
        @test g !== nothing
        g === nothing && continue
        for c in ((0.001,0.93), (0.19,0.37), (0.98,0.99))
            y = _review_map(kind,big.(c)...) .- _review_map(kind,big(0),big(0))
            @test norm(DB._curved_surrogate_value(g,c) .- y) <= 1e-15*g.diameter
            Δ = (1e-9, 0.2e-9)
            n = DB.curved_frame(P,c...)[3]
            _, exact = _review_displacement(kind,c,Δ,n)
            _, nd = DB._curved_surrogate_target_step(g,c,Δ,(0.0,0.0,0.0),n,Val(true))
            @test nd ≈ exact rtol = 2e-13
        end
    end
end
