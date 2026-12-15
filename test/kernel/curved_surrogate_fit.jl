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

@testset "Unresolved Hessian fits retry with tangents" begin
    DB = _SurrogateTestBIE
    rule = DB.gl_tensor_rule(12)
    for span in (0.4, 1.2)
        chart(u, v) = let θ = π/2 - 0.05 + 0.1v, φ = span*u
            (sin(θ)*cos(φ), sin(θ)*sin(φ), cos(θ))
        end
        origin = chart(0.0, 0.0)
        local_map(u, v) = chart(u, v) .- chart(zero(u), zero(v))
        panel = CurvedPanel(origin, local_map, rule, rule)
        tangent = DB._fit_curved_surrogate(panel; method = :tangents)
        fitted = DB._fit_curved_surrogate(panel)
        @test tangent !== nothing
        @test fitted !== nothing
        if fitted !== nothing
            for c in ((0.011, 0.96), (0.87, 0.19))
                reference = local_map(big.(c)...)
                @test norm(DB._curved_surrogate_value(fitted, c) .- reference) <=
                    1e-15*fitted.diameter + 2eps(Float64)*norm(origin)
            end
        end
    end
end

@testset "Float64-only surrogate tangent charts" begin
    DB = _SurrogateTestBIE
    kind = Val(:skew)
    map64(u::Float64, v::Float64) = _review_map(kind, u, v)
    tangents64(u::Float64, v::Float64) =
        ((1.0, 0.0, 0.39cos(1.3u + 0.7v) + 0.2v^2),
         (0.9, 0.5, 0.21cos(1.3u + 0.7v) + 0.4u*v))
    converted_tangents(u, v) = tangents64(Float64(u), Float64(v))
    rule = DB.gl_tensor_rule(8)
    for dmap in (tangents64, converted_tangents)
        P = CurvedPanel((0.0, 0.0, 0.0), map64, rule, rule; dmap)
        g = DB._fit_curved_surrogate(P)
        @test g !== nothing
        g === nothing && continue
        @test g.source_lpoints === P.lpoints
        for c in ((0.001, 0.93), (0.19, 0.37), (0.98, 0.99))
            y = _review_map(kind, big.(c)...)
            @test norm(DB._curved_surrogate_value(g, c) .- y) <= 1e-15*g.diameter
        end
    end
end

@testset "Surrogate fit rejects a collapsed polar edge" begin
    DB = _SurrogateTestBIE
    polarcap(u, v) = (0.3u*cos(v), 0.3u*sin(v), sqrt(1 - 0.09u^2) - 1)
    for p in (8, 12)
        rule = DB.gl_tensor_rule(p)
        P = CurvedPanel((0.0, 0.0, 0.0), polarcap, rule, rule)
        for method in (:hessian, :tangents, :reference), geom_tol in (1e-15, 1e-14, 1e-12)
            @test DB._fit_curved_surrogate(P; method, geom_tol) === nothing
        end
    end
    # A regular closed edge has identical endpoints.
    closed_edge(u, v) = (u, v*(1-v), v*(1-v)*(v-0.5))
    rule = DB.gl_tensor_rule(8)
    P = CurvedPanel((0.0, 0.0, 0.0), closed_edge, rule, rule)
    g = DB._fit_curved_surrogate(P)
    @test g !== nothing
    if g !== nothing
        @test !DB._curved_surrogate_has_collapsed_edge(g)
    end
end

@testset "Surrogate fit handles chart errors at a corner" begin
    DB = _SurrogateTestBIE
    function error_at_corner(u, v)
        iszero(u) && iszero(v) && error("chart undefined at the corner")
        return (u, v, u*v)
    end
    dmap(u, v) = ((1.0, 0.0, v), (0.0, 1.0, u))
    rule = DB.gl_tensor_rule(8)
    P = CurvedPanel((0.0, 0.0, 0.0), error_at_corner, rule, rule; dmap)
    for method in (:hessian, :tangents, :reference)
        @test DB._fit_curved_surrogate(P; method) === nothing
    end
end

@testset "Surrogate fit resolves the edge-dense cubic sphere chart" begin
    DB = _SurrogateTestBIE
    warp(t) = t + 0.9t*(1-t)*(2t-1)
    chart(u, v) = _review_map(Val(:small_sphere), warp(u), warp(v))
    local_map(u, v) = chart(u, v) .- chart(zero(u), zero(v))
    dmap(u, v) = (DB._map_derivative(t -> chart(t, v), u),
                  DB._map_derivative(t -> chart(u, t), v))
    rule = DB.gl_tensor_rule(16)
    panel = CurvedPanel(chart(0.0, 0.0), local_map, rule, rule; dmap)
    fitted = DB._fit_curved_surrogate(panel)
    @test fitted !== nothing
    if fitted !== nothing
        coordinates = [(u, v) for u in rule.x, v in rule.x]
        normal_error = maximum(coordinates) do c
            yu, yv = DB._curved_surrogate_tangents(fitted, c)
            normal = DB._cross3(yu, yv)
            return norm(normal ./ DB._norm3(normal) .- chart(big.(c)...))
        end
        @test normal_error <= 8eps(Float64)
    end
end

@testset "Surrogate fit bounds curvature on a strongly graded sphere" begin
    DB = _SurrogateTestBIE
    warp(t) = t + 0.95t*(1-t)*(2t-1)
    chart(u,v) = _review_map(Val(:small_sphere),warp(u),warp(v))
    lmap(u,v) = chart(u,v) .- chart(zero(u),zero(v))
    rule = DB.gl_tensor_rule(8)
    panel = CurvedPanel(chart(0.0,0.0),lmap,rule,rule)
    g = DB._fit_curved_surrogate(panel)
    @test g !== nothing
    error = 0.0
    if g !== nothing
        axis = sinpi.((0:60)./120).^2
        for u in axis, v in axis
            n = chart(u,v)
            a = DB.ForwardDiff.derivative(s -> DB.SVector(chart(s,v)),u)
            b = DB.ForwardDiff.derivative(t -> DB.SVector(chart(u,t)),v)
            d = DB._curved_surrogate_derivatives(g,(u,v))
            # On the unit sphere n⋅yᵢⱼ = -yᵢ⋅yⱼ, independently of the
            # parameterization and of the fitted second derivatives.
            for (exact_u,exact_v,fit) in ((a,a,d.yuu),(a,b,d.yuv),(b,b,d.yvv))
                scaled = g.diameter*abs(DB._dot3(n,fit)+DB._dot3(exact_u,exact_v)) / (norm(exact_u)*norm(exact_v))
                error = max(error,scaled)
            end
        end
    end
    @test error <= 1e-12
end

@testset "Surrogate fit resolves p16 rounded node normals" begin
    DB = _SurrogateTestBIE
    warp(t) = t + 0.9sinpi(2t)/(2π)
    thin(u, v) = _review_map(Val(:small_sphere), warp(u), 0.2warp(v))
    thin_local(u, v) = thin(u, v) .- thin(zero(u), zero(v))
    thin_tangents(u, v) = (DB._map_derivative(t -> thin(t, v), u),
                            DB._map_derivative(t -> thin(u, t), v))

    primal_type(x) = x isa DB.ForwardDiff.Dual ? primal_type(DB.ForwardDiff.value(x)) : typeof(x)
    function flare(u, v)
        T = primal_type(u)
        λ = T(log(9.0))
        s = λ*(T(0.5) - u)
        x = (exp(λ/2) - exp(s))/λ
        y = (v - 0.5)*exp(-s)
        return (x, sin(y), cos(y) - 1)
    end
    flare_local(u, v) = flare(u, v) .- flare(zero(primal_type(u)), zero(primal_type(u)))
    rule = DB.gl_tensor_rule(16)
    thin_panel = CurvedPanel(thin(0.0, 0.0), thin_local, rule, rule; dmap = thin_tangents)
    flare_panel = CurvedPanel(flare(0.0, 0.0), flare_local, rule, rule)
    @test DB._fit_curved_surrogate(thin_panel) !== nothing
    @test DB._fit_curved_surrogate(flare_panel) !== nothing

    @testset "Surrogate fit checks curvature between GL nodes" begin
        rule12 = DB.gl_tensor_rule(12)
        panel12 = CurvedPanel(flare(0.0, 0.0), flare_local, rule12, rule12)
        g = DB._fit_curved_surrogate(panel12)
        @test g !== nothing
        if g !== nothing
            u = 1 - (1-last(rule12.x))/16
            d = DB._curved_surrogate_derivatives(g,(u,0.5))
            # At the centre of the flared cylinder, the exact u second
            # derivative has zero projection onto the cylinder normal.
            xu = exp(log(9.0)*(0.5-u))
            @test g.diameter*abs(d.yuu[3])/xu^2 <= 512e-15
        end
    end
end

include("curved_surrogate_fit_edge.jl")

@testset "Unresolved GL fit limits precise sampling" begin
    DB = _SurrogateTestBIE
    precise_samples = Ref(0)
    modes = [besselj(k,5e-4) for k in -14:14]
    function ripple(u, v)
        u isa BigFloat && (precise_samples[] += 1)
        x, z = modes[15]*u, zero(u)
        for (k, mode) in zip(-14:14,modes)
            iszero(k) && continue
            ω = 32k
            x += mode*sin(ω*u)/ω
            z += mode*(1-cos(ω*u))/ω
        end
        return (x,v,z)
    end
    rule = DB.gl_tensor_rule(12)
    panel = CurvedPanel((0.0,0.0,0.0),ripple,rule,rule)
    @test DB._fit_curved_surrogate(panel) === nothing
    @test precise_samples[] <= 1
end

@testset "Small root transforms use the same DCT convention as FFTW" begin
    DB = _SurrogateTestBIE
    for n in (8, 16)
        values = [sinpi((i * j + k) / (2n)) for k in 1:3, i in 1:n, j in 1:n]
        reference = DB.FFTW.r2r!(copy(values), DB.FFTW.REDFT10, (2, 3))
        actual = DB._surrogate_roots_transform!(values)
        @test sum(abs, actual - reference) <= 8eps(Float64) * sum(abs, reference)
        @test actual === values
    end
end

@testset "Second-axis Chebyshev integration preserves coefficient bits" begin
    DB = _SurrogateTestBIE
    for (m, n) in ((1, 1), (3, 5), (16, 8))
        input = [DB._CurvedCoeff(cos(i + j), sin(i - j), cos(i * j)) for i in 1:m, j in 1:n]
        expected = permutedims(DB._surrogate_integrate_u(permutedims(input)))
        actual = DB._surrogate_integrate_v(input)
        @test size(actual) == size(expected)
        @test reinterpret(UInt64, vec(actual)) == reinterpret(UInt64, vec(expected))
    end
end
