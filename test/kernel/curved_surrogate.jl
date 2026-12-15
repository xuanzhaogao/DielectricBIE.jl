using FastGaussQuadrature: gausslegendre
using LinearAlgebra: norm, normalize

const _SurrogateTestBIE = DielectricBIE

function _surrogate_test_panel(p, κ; map = (u, v) -> (u, 2v, κ * (u^2 + u*v + v^2)), flip = false)
    rule = _SurrogateTestBIE.gl_tensor_rule(p)
    return CurvedPanel((100.0, -200.0, 300.0), map, rule, rule; flip)
end

function _surrogate_test_leaf(g, points, positions, jacobians, normals)
    _SurrogateTestBIE._curved_leaf_geometry!(positions, jacobians, normals, g, points)
    return @allocated _SurrogateTestBIE._curved_leaf_geometry!(positions, jacobians, normals, g, points)
end

@testset "Curved geometry surrogate" begin
    DB = _SurrogateTestBIE
    panel = _surrogate_test_panel(4, 0.25; flip = true)
    g = DB._fit_curved_surrogate(panel)
    @test g !== nothing
    if g !== nothing
        @test size(g.coeffs) == (3, 3)
        @test g.anchor == panel.anchor
        points = [(0.01, 0.9), (0.5, 0.5), (1.0, 0.0)]
        positions = similar(panel.points, length(points))
        normals = similar(positions)
        jacobians = zeros(length(points))
        @test _surrogate_test_leaf(g, points, positions, jacobians, normals) == 0
        for (i, (u, v)) in enumerate(points)
            yu, yv, n, J = DB.curved_frame(panel, u, v)
            jets = DB._curved_surrogate_derivatives(g, (u, v))
            @test norm(positions[i] .- panel.lmap(u, v)) < 2e-15
            @test norm(normals[i] .- n) < 2e-15
            @test jacobians[i] ≈ J rtol = 2e-15
            @test norm(jets.yu .- yu) < 2e-15
            @test norm(jets.yv .- yv) < 2e-15
            @test norm(jets.yuu .- (0.0, 0.0, 0.5)) < 2e-15
            @test norm(jets.yuv .- (0.0, 0.0, 0.25)) < 2e-15
            @test norm(jets.yvv .- (0.0, 0.0, 0.5)) < 2e-15
        end
        for c in ((0.4, 0.6), (1e-12, 0.3)), h in (0.1, 1e-7, 1e-14)
            Δ = (h, -h/2)
            a = big.(c)
            b = a .+ big.(Δ)
            reference = panel.lmap(b...) .- panel.lmap(a...)
            linear = (big(Δ[1]), 2big(Δ[2]),
                      (2a[1] + a[2])*big(Δ[1])/4 + (a[1] + 2a[2])*big(Δ[2])/4)
            displacement, remainder = DB._curved_surrogate_step(g, c, Δ)
            @test norm(displacement .- reference) <= 3e-15 * norm(reference)
            @test norm(remainder .- (reference .- linear)) <= 3e-15 * norm(reference .- linear)
            w = (0.1h, 0.2h, -0.1h)
            n = (0.1, -0.2, 1.0)
            d, nd = DB._curved_surrogate_target_step(g, c, Δ, w, n)
            @test norm(d .- (w .- reference)) <= 3e-15 * norm(reference)
            @test nd ≈ sum(big.(n) .* (big.(w) .- reference)) rtol = 3e-15
        end
    end
    anisotropic = _surrogate_test_panel(4, 0.0; map = (u, v) -> (u, v, u^3))
    @test size(DB._fit_curved_surrogate(anisotropic).coeffs) == (4, 2)
    oscillatory = _surrogate_test_panel(4, 0.0; map = (u, v) -> (u, v, sin(120u)))
    @test DB._fit_curved_surrogate(oscillatory; max_degree = 12) === nothing
end

@testset "Lifted curvature check on a graded gnomonic chart" begin
    DB = _SurrogateTestBIE
    warp(q) = q+0.95q*(1-q)*(2q-1)
    function sphere(u,v)
        x,y,z = warp(u)/8-1,warp(v)/8-1,one(u)
        s = sqrt(x^2+y^2+z^2)
        return (x/s,y/s,z/s)
    end
    local_map(u,v) = sphere(u,v) .- sphere(zero(u),zero(v))
    for p in (8,12)
        rule = DB.gl_tensor_rule(p)
        panel = CurvedPanel(sphere(0.0,0.0),local_map,rule,rule)
        g = DB._fit_curved_surrogate(panel)
        @test g !== nothing
        if g !== nothing
            for uv in ((0.001,0.997),(0.25,0.5),(0.973,0.02))
                actual = DB._curved_surrogate_value(g,uv)
                expected = local_map(BigFloat.(uv)...)
                @test norm(actual .- expected) <= 1e-15g.diameter
            end
        end
    end
end

function _surrogate_test_reference(panel, target, κ, order)
    z, w = gausslegendre(order)
    t, w = (z .+ 1) ./ 2, w ./ 2
    x = panel.ru.x
    p = length(x)
    c = (x[cld(target, p)], x[mod1(target, p)])
    corners = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
    sl = zeros(p^2)
    dt = zeros(p^2)
    _, _, n, _ = _SurrogateTestBIE.curved_frame(panel, c...)
    cardinal(k, q) = prod((q - x[m]) / (x[k] - x[m]) for m in eachindex(x) if k != m)
    for i in eachindex(corners)
        a = corners[i] .- c
        b = corners[mod1(i + 1, 4)] .- c
        area = abs(a[1]*b[2] - a[2]*b[1])
        # Split the sharper triangles into comparable angular pieces for
        # the reference. Direct Gauss quadrature on each piece is independent
        # of the production sinh map.
        cuts = sort!(unique!([0.0, clamp(-a[1]/(b[1]-a[1]), 0.0, 1.0),
                              clamp(-a[2]/(b[2]-a[2]), 0.0, 1.0), 1.0]))
        for piece in 1:length(cuts)-1, q in eachindex(t), l in eachindex(t)
            span = cuts[piece+1] - cuts[piece]
            angle = cuts[piece] + span*t[q]
            h, k = (1 - angle) .* a .+ angle .* b
            r = t[l]
            u, v = c .+ r .* (h, k)
            z1 = κ * ((2c[1] + c[2])*h + (c[1] + 2c[2])*k)
            z2 = κ * (h*h + h*k + k*k)
            length_per_r = norm((h, 2k, z1 + r*z2))
            jacobian = norm((-2κ*(2u + v), -κ*(u + 2v), 2.0))
            weight = area * span * w[q] * w[l] * jacobian / (4π * length_per_r)
            nd_over_r2 = -n[3] * z2
            for j_u in eachindex(x), j_v in eachindex(x)
                j = (j_u - 1)*p + j_v
                value = weight * cardinal(j_u, u) * cardinal(j_v, v)
                sl[j] += value
                dt[j] += value * nd_over_r2 / length_per_r^2
            end
        end
    end
    return sl, dt
end

function _surrogate_test_self!(row, stencils, scratch, node)
    _SurrogateTestBIE._curved_gl_self_row!(row, stencils, scratch, node, Val(:dt))
    return @allocated _SurrogateTestBIE._curved_gl_self_row!(row, stencils, scratch, node, Val(:dt))
end

@testset "Curved GL Duffy self rows" begin
    DB = _SurrogateTestBIE
    for (p, κ) in ((8, 0.0), (4, 0.25))
        panel = _surrogate_test_panel(p, κ)
        g = DB._fit_curved_surrogate(panel)
        stencil = DB._curved_gl_self_stencils(panel, g; radial_order = p + 8, angular_order = 48)
        scratch = DB._CurvedGLSelfWorkspace(stencil)
        row = zeros(p^2)
        @test _surrogate_test_self!(row, stencil, scratch, 1) == 0
        for j in (1, cld(p^2, 2), p^2)
            reference = _surrogate_test_reference(panel, j, κ, 96)
            for (kernel, oracle) in zip((Val(:sl), Val(:dt)), reference)
                DB._curved_gl_self_row!(row, stencil, scratch, j, kernel)
                @test sum(abs, row .- oracle) <= 1e-12 * sum(abs, oracle)
            end
        end
        @test_throws ArgumentError DB._curved_gl_self_stencils(panel, g; radial_order = p - 1)
    end
end

@testset "Curved GL radial convergence on a sphere" begin
    DB = _SurrogateTestBIE
    p = 12
    # A quarter of the gnomonic cube-sphere face includes a corner where
    # the chart metric varies appreciably along the long Duffy rays.
    sphere_map = (u, v) -> begin
        x = (u - 1, v - 1, one(u))
        x ./ sqrt(sum(abs2, x))
    end
    panel = _surrogate_test_panel(p, 0.0; map = sphere_map)
    g = DB._fit_curved_surrogate(panel)
    selected = DB._curved_gl_self_stencils(panel, g)
    refined = DB._curved_gl_self_stencils(panel, g; radial_order = p + 24)
    work, oracle_work = map(DB._CurvedGLSelfWorkspace, (selected, refined))
    row, oracle = zeros(p^2), zeros(p^2)
    largest = 0.0
    for j in eachindex(panel.points)
        DB._curved_gl_self_row!(row, selected, work, j, Val(:sl))
        DB._curved_gl_self_row!(oracle, refined, oracle_work, j, Val(:sl))
        largest = max(largest, sum(abs, row .- oracle)/sum(abs, oracle))
    end
    @test largest <= 1e-12
end

include("curved_surrogate_reference.jl")

@testset "Curved surrogate review charts" begin
    DB = _SurrogateTestBIE
    for name in (:skew, :small_sphere, :torus, :cylinder2, :cylinder4)
        orders = name in (:skew, :cylinder2, :cylinder4) ? (8,12,16,20) : (8,12,16)
        for p in orders
            kind = Val(name)
            P = _review_panel(DB, kind, p)
            g = DB._fit_curved_surrogate(P)
            @test g !== nothing
            g === nothing && continue
            S = DB._curved_gl_self_stencils(P, g)
            W = DB._CurvedGLSelfWorkspace(S)
            row = zeros(p^2)
            for j in (1, p, p^2-p+1, p^2, (p÷2)*p+1)
                ref = _review_reference(kind, P, j, 32)
                for (kernel, exact) in zip((Val(:sl), Val(:dt)), ref)
                    DB._curved_gl_self_row!(row, S, W, j, kernel)
                    @test sum(abs, row .- exact) <= 1e-12 * sum(abs, exact)
                end
            end
        end
    end
    for name in (:skew, :small_sphere, :torus)
        P = _review_panel(DB, Val(name), 8)
        g = DB._fit_curved_surrogate(P)
        c = (1e-12, 0.3)
        a, v = big.(c)
        Δ = (1e-12, 0.7e-12)
        w = (0.0, 0.0, 0.0)
        yu, yv = P.dmap(a, v)
        nh = normalize(collect(DB._cross3(yu, yv)))
        n = Tuple(Float64.(nh))
        exact = P.lmap((big.(c) .+ big.(Δ))...) .- P.lmap(a,v)
        linear = yu .* big(Δ[1]) .+ yv .* big(Δ[2])
        _, nd = DB._curved_surrogate_target_step(g, c, Δ, w, n, Val(true))
        @test nd ≈ -dot(n, exact .- linear) rtol = 1e-12
    end
end

@testset "Curved GL sphere orientations and workspace" begin
    DB = _SurrogateTestBIE
    for p in (4,8,12,16), flip in (false,true)
        P = _review_panel(DB, Val(:sphere), p; flip)
        g = DB._fit_curved_surrogate(P)
        S = DB._curved_gl_self_stencils(P, g)
        W = DB._CurvedGLSelfWorkspace(S)
        sl, dt = zeros(p^2), zeros(p^2)
        for j in eachindex(P.points)
            DB._curved_gl_self_row!(sl, S, W, j, Val(:sl))
            DB._curved_gl_self_row!(dt, S, W, j, Val(:dt))
            factor = copysign(0.5, dot(P.normals[j], P.points[j]))
            @test sum(abs, dt .- factor.*sl) <= 1e-12 * sum(abs, dt)
        end
    end
    P = _surrogate_test_panel(8, 0.25)
    cheap = DB._CurvedGLSelfWorkspace(DB._curved_gl_self_stencils(P, DB._fit_curved_surrogate(P)))
    Q = _review_panel(DB, Val(:sphere), 8)
    S = DB._curved_gl_self_stencils(Q, DB._fit_curved_surrogate(Q))
    @test_throws DimensionMismatch DB._curved_gl_self_row!(zeros(64), S, cheap, 1, Val(:dt))
end

@testset "Curved surrogate Float64 chart fallback" begin
    DB = _SurrogateTestBIE
    for kind in (Val(:cylinder4), Val(:sphere), Val(:small_sphere))
        P = _review_panel(DB, kind, 8; float_only = true)
        g = DB._fit_curved_surrogate(P)
        @test g !== nothing
        if g !== nothing
            for c in ((0.01, 0.8), (0.437, 0.291))
                y = _review_map(kind,big.(c)...) .- _review_map(kind,big(0),big(0))
                @test norm(DB._curved_surrogate_value(g,c) .- y) <= 1e-15*g.diameter
            end
        end
    end
    function float_map(u, v)
        if !(u isa Float64)
            throw(TypeError(:float_map, "", Float64, u))
        end
        return (u, v, u*v/4)
    end
    dmap(u, v) = ((1.0,0.0,v/4), (0.0,1.0,u/4))
    rule = DB.gl_tensor_rule(8)
    P = CurvedPanel((0.0,0.0,0.0), float_map, rule, rule; dmap)
    @test DB._fit_curved_surrogate(P) !== nothing
    function invalid_boundary(u, v)
        iszero(u) && throw(TypeError(:invalid_boundary, "", Float64, nothing))
        return (u,v,u*v/4)
    end
    P = CurvedPanel((0.0,0.0,0.0), invalid_boundary, rule, rule; dmap)
    @test DB._fit_curved_surrogate(P) === nothing
end

include("curved_surrogate_fit.jl")

include("curved_surrogate_near.jl")
include("curved_surrogate_near_review.jl")
include("curved_surrogate_box_series.jl")
include("curved_surrogate_batch.jl")
include("curved_surrogate_admission.jl")
include("curved_surrogate_self_batch.jl")
include("curved_surrogate_gcq_batch.jl")
