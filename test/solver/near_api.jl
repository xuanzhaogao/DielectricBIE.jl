using DielectricBIE
import DielectricBIE as BI
using LinearAlgebra, SparseArrays, Test
include("../kernel/near_reference.jl")

near_api_square(r, s = r; side = 1.0, z = 0.0, kind = :gl) =
    TensorPanel((0.0, 0.0, 1.0), (0.0, 0.0, z), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0), side, side, r, s, kind, 1)

@testset "wrapper_call_forms and custom_flat_map" begin
    gl = gl_tensor_rule(4)
    P = CurvedPanel((0.0, 0.0, 0.0), (u, v) -> (u, v, zero(u)), gl, gl)
    itf = DielectricInterface([P], [2.0], [1.0])
    params = (; admission = :planar, assume_flat = true, η_gcq = 1.75, η_leaf = 1.2, max_depth = 95)
    @test_deprecated r"GCQNearQuad" PlanarProductNearQuad()
    @test_deprecated r"GCQNearQuad" PlanarProductNearQuad(1.75, 1.2, 95, false, false)
    q = PlanarProductNearQuad(η = 1.75, η_leaf = 1.2, max_depth = 95, symmetry = false)
    @test q === GCQNearQuad(; params..., reuse = false)
    for k in (:duffy, :endpoint_rule, :self, :split)
        @test_throws "one rule" PlanarProductNearQuad(; k => true)
    end

    @test_deprecated r"near_corrections" planar_slp_corrections(itf; q)
    @test planar_slp_corrections(itf; q) == near_corrections(q, itf; kernel = :sl)
    @test BI._builder_geom(P, BI._near_config(q)) isa BI._AffineGeom
    σ = collect(range(-1.0, 2.0; length = length(P.points)))
    X = first(BI._node_coords(itf))
    T = [0.1 0.25 1.25; 0.2 0.5 0.5; 0.01 -0.31 0.8]
    @test_deprecated r"η_gcq = 1.5.*max_depth = 80.*reuse = q.reuse" planar_slp_nodes(itf, σ; q)
    @test_deprecated r"η_gcq = 1.5.*max_depth = 80.*reuse = false" planar_slp_potential(itf, σ, T; q, chunk = 1)

    defaults = (; admission = :planar, assume_flat = true, η_gcq = 1.5, max_depth = 80, far = :direct)
    @test potential_operator(GCQPotential(; defaults..., scope = :all, reuse = true), itf, X) * σ ==
          planar_slp_nodes(itf, σ)
    @test potential_operator(GCQPotential(; defaults..., scope = :none, reuse = false), itf, T) * σ ==
          planar_slp_potential(itf, σ, T)
    for far in (:direct, SCTLFarField(; tol = 1e-11))
        ev = GCQPotential(; params..., far, scope = :all, reuse = q.reuse)
        @test planar_slp_nodes(itf, σ; q, far) == potential_operator(ev, itf, X) * σ
        ev = GCQPotential(; params..., far, scope = :none, reuse = false)
        for chunk in (1, 2, 64, 100)
            f = far === :direct ? :direct : :fmm
            @test planar_slp_potential(itf, σ, T; q, far = f, fmm_tol = 1e-11, chunk) ==
                  potential_operator(ev, itf, T) * σ
        end
    end

    p = near_api_square(gl)
    box = DielectricInterface([p, near_api_square(gl; z = 0.1)], [2.0, 2.0], [1.0, 1.0])
    σbox = vcat(σ, reverse(σ))
    @test_deprecated r"near_corrections" laplace3d_DT_tensor_corrections(box)
    C, stats = laplace3d_DT_tensor_corrections(box; reuse = false, quad_tol = 1e-9, η_gcq = 3,
                                              gcq_far = :direction, sources = (1,))
    @test C == near_corrections(GCQNearQuad(reuse = false, quad_tol = 1e-9, η_gcq = 3, gcq_far = :direction), box, [1])
    @test stats.pairs == stats.unique == length(p.points)
    @test_deprecated r"summation = :replace" potential_tensor(box, σbox, p.points)
    ev = GCQPotential(; quad_tol = 1e-9, η_gcq = 3, gcq_far = :direction, far = :direct,
                      scope = :gl, summation = :replace)
    @test potential_tensor(box, σbox, p.points; quad_tol = 1e-9, η_gcq = 3, gcq_far = :direction) ==
          potential_operator(ev, box, stack(p.points)) * σbox
end

@testset "replacement sum at an unsnapped GCQ node" begin
    ru = gcq_tensor_rule(edge_gcq_rule(10.0, 1.0; tol = 1e-10))
    p = near_api_square(ru, gl_tensor_rule(6); kind = :edge)
    itf = DielectricInterface([p], [10.0], [1.0])
    σ = ones(length(p.points))
    x = p.points[1] .+ (0.0, 0.0, 1e-13)
    X = reshape(collect(x), 3, 1)
    Xs, owners = BI._snap_targets(itf.panels, :gl, X)
    @test Xs == X && isempty(only(owners))
    legacy = only(potential_tensor(itf, σ, [x]))
    correction = only(potential_operator(GCQPotential(far = :direct, scope = :gl), itf, X) * σ)
    # The full node sum is cancelled on this near panel. Its rounding depends on the summation order.
    node_sum = sum(abs(p.weights[j] * σ[j]) / (4π * norm(x .- p.points[j])) for j in eachindex(p.points))
    correction_error = abs(correction - legacy)
    rounding_bound = 16eps(Float64) * node_sum
    @info "GCQ-node potential at height 1e-13" legacy correction correction_error rounding_bound
    @test correction_error <= rounding_bound
    ev = GCQPotential(far = :direct, scope = :gl, summation = :replace)
    replacement = only(potential_operator(ev, itf, X) * σ)
    @info "GCQ-node public replacement" replacement
    @test replacement == legacy
    @test correction_error > abs(replacement - legacy)
    @test_throws ArgumentError GCQPotential(summation = :replace)
end

@testset "replacement sum with integer permittivities" begin
    p = near_api_square(gl_tensor_rule(4))
    int_itf = DielectricInterface([p], [2], [1])
    float_itf = DielectricInterface([p], [2.0], [1.0])
    σ = ones(length(p.points))
    X = [0.5 0.5; 0.5 0.5; 0.2 64.0]  # one near target and one far target
    correction = GCQPotential(far = :direct, scope = :gl)
    uc = potential_operator(correction, int_itf, X) * σ
    ev = GCQPotential(far = :direct, scope = :gl, summation = :replace)
    uf = potential_operator(ev, float_itf, X) * σ
    @test all(isapprox.(uf, uc; rtol = 8eps(Float64)))
    ui = potential_operator(ev, int_itf, X) * σ
    @test eltype(ui) === Float64
    @test ui == uf
end

struct NearAPIProbe
    min_distance::Base.RefValue{Float64}
end
function (k::NearAPIProbe)(d)
    k.min_distance[] = min(k.min_distance[], maximum(abs, d))
    return 1.0
end

@testset "tensor_eta_square" begin
    p = near_api_square(gl_tensor_rule(3); side = 2.0)
    # The point is 12.1 from the centre but 11.1 from the closest point on the square.
    x = (13.1, 1.0, 0.0)
    probe = NearAPIProbe(Ref(Inf))
    @test_deprecated r"near traversal" tensor_near_row(probe, p, x; η = 6, ws = nothing)
    capped = NearAPIProbe(Ref(Inf))
    tensor_near_row(capped, p, x; η = 6, maxdepth = 0, ws = nothing)
    @test probe.min_distance[] < capped.min_distance[]
    walk = NearAPIProbe(Ref(Inf))
    tensor_near_row(walk, p, x; η = 6, ws = :ignored)
    @test walk.min_distance[] == probe.min_distance[]
end

@testset "nondefault_depth_cap" begin
    r = gl_tensor_rule(3)
    p = near_api_square(r)
    vr = 0.625 + 2.0^-48
    x = (0.0, vr, 2.0^-240)
    probe = NearAPIProbe(Ref(Inf))
    @test sum(tensor_near_row(probe, p, x; maxdepth = 200)) ≈ 1
    @test probe.min_distance[] < 2.0^-198
    shallower = NearAPIProbe(Ref(Inf))
    tensor_near_row(shallower, p, x; maxdepth = 199)
    @test probe.min_distance[] < shallower.min_distance[]
    g = BI._near_geom(p)
    ur, v, w = BI._near_point(p, g, x)
    T = BI._NearTargets([ur], [v], reshape(collect(w), 3, 1), nothing)
    leaves = BI._NearBox[]
    BI._near_walk!(g, r, r, T, BI._NearWS(), [1], BI._near_roots(r, r);
                   admission = BI._RectAdmission(1.5), max_depth = 200) do b, _
        push!(leaves, b)
    end
    @test maximum(b -> b.depth, leaves) == 200
    deep = filter(b -> b.depth == 200 && BI._origin_nterms(b.ov) >= 3, leaves)
    @test !isempty(deep)
    exact(x) = Rational{BigInt}(x)
    interval(o, a, b) = sum(exact, BI._origin_terms(o)) .+ (exact(a), exact(b))
    @test any(deep) do b
        lo, hi = interval(b.ov, b.va, b.vb)
        lo < hi == exact(vr)
    end
    area = sum(leaves) do b
        u0, u1 = interval(b.ou, b.ua, b.ub)
        v0, v1 = interval(b.ov, b.va, b.vb)
        (u1 - u0) * (v1 - v0)
    end
    @test area == 1
    # A cut through the deepest boxes meets consecutive intervals at the exact same coordinates.
    ucut = 1 // big(2)^201
    cut = sort!([interval(b.ov, b.va, b.vb) for b in leaves
                 if let (lo, hi) = interval(b.ou, b.ua, b.ub); lo <= ucut < hi; end])
    @test first(cut)[1] == 0 && last(cut)[2] == 1
    @test all(cut[i][2] == cut[i + 1][1] for i in 1:length(cut)-1)
end

@testset "tensor_near_row with a regular kernel at zero separation" begin
    p = near_api_square(gl_tensor_rule(16))
    @test sum(tensor_near_row(Returns(1.0), p, (0.5, 0.5, 0.0); maxdepth = 0)) ≈ 1
end

@testset "unclusterable_rule" begin
    z, wz = BI.gausslegendre(4)
    segs = [(0.1, 0.4), (0.5, 1.0)]
    x = vcat([a .+ (b - a) .* (1 .+ z) ./ 2 for (a, b) in segs]...)
    w = vcat([(b - a) / 2 .* wz for (a, b) in segs]...)
    r = TensorRule1D(x, w, segs, z, wz, Matrix{Float64}(I, length(x), length(x)), 0.0)
    gl = gl_tensor_rule(4)
    p = near_api_square(r, gl)
    @test length(BI._near_roots(r, gl)) == 2
    kern(d) = inv(4π * norm(d))
    t = (0.42, 0.24, 0.005)
    ref = _near_row_ref(kern, p, t; η = 6, M = 24)
    @test maximum(abs, tensor_near_row(kern, p, t; η = 6) - ref) / sum(abs, ref) < 1e-13
end

@testset "default near routes" begin
    V = [1.0 -1 0 0 0 0; 0 0 1 -1 0 0; 0 0 0 0 1 -1]
    F, _ = orient_outward(V, [1 3 2 4 3 2 4 1; 3 2 4 1 1 3 2 4; 5 5 5 5 6 6 6 6])
    patches, quads = polyhedron_patches(V, F; eps_in = 2.0)
    itf, _, _ = polyhedron_mesh(CurvedGeometry(patches), quads; nlev = 0, n_quad = 4, tol = 1e-4, corner = :gcq)
    planar = near_corrections(PlanarProductNearQuad(), itf)
    @test GCQNearQuad().admission === :auto
    @test BI._near_config(default_near_quadrature(itf), itf).admission === :planar
    @test near_corrections(default_near_quadrature(itf), itf) == planar
    @test near_corrections(GCQNearQuad(), itf) == planar
    T = [0.1; 0.2; 1.5;;]
    σ = ones(size(planar, 2))
    @test potential_operator(GCQPotential(), itf, T) * σ ==
          potential_operator(GCQPotential(admission = :planar, η_gcq = 1.5, max_depth = 80), itf, T) * σ
    @test potential_operator(GCQPotential(far = :direct, scope = :none), itf, T) * σ ==
          planar_slp_potential(itf, σ, T)
    for build in (GCQNearQuad, GCQPotential)
        config(q, mesh) = let cf = BI._near_config(q, mesh)
            (cf.admission, cf.η, cf.max_depth)
        end
        @test config(build(), itf) == (:planar, 1.5, 80)
        @test config(build(η_gcq = 2.0), itf) == (:planar, 2.0, 80)
        @test config(build(max_depth = 120), itf) == (:planar, 1.5, 120)
        p = near_api_square(gl_tensor_rule(4))
        box = DielectricInterface([p], [2.0], [1.0])
        @test config(build(), box) == (:tensor, 2.0, 120)
        @test config(build(admission = :planar), itf) == (:planar, 2.0, 120)
    end
    @test !BI._on_builder(GCQPotential(admission = :tensor), itf)
    @test !BI._on_builder(GCQNearQuad(admission = :tensor), itf)

    sphere = BI._precompile_sphere_mesh().interface
    @test BI._near_config(default_near_quadrature(sphere), sphere).admission === :tensor
    @test !BI._on_builder(GCQNearQuad(), sphere)
    @test !BI._on_builder(GCQPotential(), sphere)
    @test BI._on_builder(GCQPotential(admission = :planar), sphere)
    σsphere = ones(BI.num_points(sphere))
    @test potential_operator(GCQPotential(far = :direct), sphere, T) * σsphere ==
          potential_operator(GCQPotential(far = :direct, admission = :tensor), sphere, T) * σsphere
end

# As in deprecated_wrappers.jl, @test_deprecated checks the message with --depwarn=yes.
# The default suite runs this file once in a child with warnings enabled.
if Base.JLOptions().depwarn == 0
    @testset "near API warnings under the default suite" begin
        code = "using Test; @testset \"Near API warnings\" begin include($(repr(@__FILE__))) end"
        @test success(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) --depwarn=yes -t 1 -e $code`)
    end
end
