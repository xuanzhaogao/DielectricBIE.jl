using SpecialFunctions: besselj

@testset "Surrogate fit resolves ripple at graded GCQ nodes" begin
    DB = _SurrogateTestBIE
    patches = lens_patches(1.0, π/3, π/3, 4.0, 4.0, 1.0)
    mesh = curved_gcq_mesh(CurvedGeometry(patches); nlev = 1, n_quad = 12, tol = 1e-6)
    template = first(p for p in mesh.interface.panels if !DB.is_gl_panel(p))
    amplitude, frequency = 1.33e-2, 16.0
    orders = -14:14
    modes = [besselj(k, amplitude) for k in orders]
    function ripple(u, v)
        x, z = modes[15]*u, zero(u)
        for (k, mode) in zip(orders, modes)
            iszero(k) && continue
            omega = k*frequency
            x += mode*sin(omega*u)/omega
            z += mode*(1-cos(omega*u))/omega
        end
        return (x,v,z)
    end
    panel = CurvedPanel((0.0, 0.0, 0.0), ripple, template.ru, template.rv; kind = :edge, flip = true)
    @test DB._fit_curved_surrogate(panel; max_degree = 48) === nothing

    g = DB._fit_curved_surrogate(panel)
    @test g !== nothing
    if g !== nothing
        @test 48 < maximum(size(g.coeffs)) - 1 <= 64
        error = 0.0
        for (i,u) in enumerate(panel.ru.x), (j,v) in enumerate(panel.rv.x)
            _, _, normal, _ = DB.curved_frame(panel,u,v)
            yu,yv = DB._curved_surrogate_tangents(g,(u,v))
            actual = DB._cross3(yv,yu)
            actual = actual ./ DB._norm3(actual)
            error = max(error, norm(actual .- normal))
        end
        @test error <= 1e-15
    end
end

@testset "Graded lens resolves from Float64 curvature" begin
    DB = _SurrogateTestBIE
    θ = π/3
    patches = lens_patches(1.0, θ, θ, 4.0, 4.0, 1.0)
    mesh = curved_gcq_mesh(CurvedGeometry(patches); nlev = 4, n_quad = 12, tol = 1e-12)
    panels = filter(p -> p.kind === :edge, mesh.interface.panels)
    @test length(panels) == 16
    for panel in panels[1:2]
        g = DB._fit_surrogate_from_hessian(panel, 1e-15, 64)
        @test g !== nothing
        if g !== nothing
            tangents = DB._surrogate_node_tangents(panel)
            @test DB._surrogate_nodes_resolved(g, panel, tangents, 1e-15;
                                               sample_atol = 2eps(Float64)*norm(panel.anchor))
        end
    end
end
