using DielectricBIE, LinearAlgebra, Test
import DielectricBIE as BI

include("../fixtures/curved_builder_contact_rows.jl")

_cb_interface(panels) =
    DielectricInterface{eltype(panels), Float64}(panels, fill(4.0, length(panels)), ones(length(panels)))

_cb_row_error(B, reference) = sum(abs, vec(B) - reference) / sum(abs, reference)

function _cb_panel(order)
    r = BI.gl_tensor_rule(order)
    map(u, v) = (u, v, (u^2 + v^2) / 8)
    dmap(u, v) = ((1, 0, u / 4), (0, 1, v / 4))
    return CurvedPanel((0.0, 0.0, 0.0), map, r, r; dmap)
end

@testset "Curved builder recovers the tangent at a smooth chart pole" begin
    r = BI.gl_tensor_rule(16)
    function polar(u, v)
        a, b = u - 0.5, v - 0.5
        ρ = hypot(a, b)
        return (a, b, sqrt(1 - ρ^2) - 1)
    end
    P = CurvedPanel((0.0, 0.0, 1.0), polar, r, r)
    @test !all(isfinite, Iterators.flatten(BI.curved_frame(P, 0.5, 0.5)[1:2]))
    tangent = BI._tangents(P, 0.5, 0.5)
    finite = all(isfinite, Iterators.flatten(tangent))
    @test finite
    if finite
        @test maximum(abs, tangent[1] .- (1, 0, 0)) < 2e-12
        @test maximum(abs, tangent[2] .- (0, 1, 0)) < 2e-12
        itf = _cb_interface([P])
        x = reshape([0.0, 0.0, 1.4], 3, 1)
        p = BI._near_potential(itf, x, GCQPotential(far = :direct); node_rule = false)
        @test p.tsl[1] == [1]
        @test all(isfinite, p.blocks[1])

        # Arrange for the first path-integration point to hit the pole exactly.
        Δ = (1e-5, 1e-5)
        σ = (1 + BI._DIFF_GL[2][1][1]) / 2
        c = (0.5, 0.5) .- σ .* Δ
        @test c .+ σ .* Δ == (0.5, 0.5)
        normal = BI.curved_frame(P, c...)[3]
        Q = CurvedPanel(P.anchor, polar, r, r; dmap = (u, v) -> BI._tangents_at(P, u, v))
        for panel in (P, Q)
            step, nd = BI._curved_step_nd(panel, c, Δ, normal)
            @test all(isfinite, step)
            @test nd ≈ -sum(abs2, step) / 2 rtol = 1e-8
        end
    end
end

@testset "Curved builder placement is independent of a distant target" begin
    P = _cb_panel(4)
    itf = _cb_interface([P])
    point = collect(BI.curved_lpoint(P, 0.6, 0.4))
    normal = collect(BI.curved_frame(P, 0.6, 0.4)[3])
    node = collect(P.points[6])
    nodenormal = collect(P.normals[6])
    X = hcat(point, point + 3e-14 * normal, node, node + 2e-12 * nodenormal, [1e3, 0.0, 0.0])
    q = GCQPotential(far = :direct)
    hb = BI._snap_floor(itf.panels)
    Xs, owners = BI._snap_targets(itf.panels, q.scope, X; hbox = hb)
    T = BI._panel_targets(itf.panels, [BI._CurvedGeom(P)], 1, [1, 2, 3, 4], Xs, nothing, owners, :sl; hon = hb)
    first_is_self = T.cell[1] != (0, 0) && all(iszero, T.w[:, 1])
    @test first_is_self
    @test T.cell[2] == (0, 0) && any(!iszero, T.w[:, 2])
    @test map(!isempty, owners) == [false, false, true, false, false]
    if first_is_self
        batch = BI._near_potential(itf, X, q)
        @test batch.stats.self_rows == 2
        for j in 1:4
            one = BI._near_potential(itf, X[:, j:j], q)
            @test one.Xs[:, 1] == batch.Xs[:, j]
            @test one.owners[1] == batch.owners[j]
            @test one.blocks[1][1, :] == batch.blocks[1][j, :]
        end
    end
end

@testset "Curved normal displacement accepts a Float64 normal" begin
    P = _cb_panel(4)
    c, Δ = (0.37, 0.61), (0.001, 0.002)
    normal = BI.curved_frame(P, c...)[3]
    bad_normal = (BI.ForwardDiff.Dual{Nothing}(normal[1], 1.0), normal[2], normal[3])
    @test_throws MethodError BI._curved_step_nd(P, c, Δ, bad_normal)
    step, nd = BI._curved_step_nd(P, c, Δ, normal)
    @test step == BI._curved_step(P, c, Δ)
    @test nd ≈ BI._curved_nd_hess(P, c, Δ, normal)
end

@testset "Curved reference routing and node-rule policy" begin
    P = _cb_panel(4)
    itf = _cb_interface([P])
    X, N = BI._node_coords(itf)
    q = GCQNearQuad(reuse = false)
    @test_throws ArgumentError near_corrections(q, itf; kernel = :sl)

    has_reference = isdefined(BI, :_ExactCurvedNear) && isdefined(BI, :_ExactCurvedPotential)
    @test has_reference
    if has_reference
        exact = BI._ExactCurvedNear(q)
        owners = BI._node_owners(itf)
        policy = BI._NodeRulePolicy(0.38)
        for k in (:dt, :sl)
            normals = k === :dt ? N : nothing
            tsl, raw, st = BI._near_panel_blocks(itf, k, X, normals, owners; q = exact, policy,
                                                node_rule = false)
            @test st.self_rows == size(X, 2)
            C = near_corrections(exact, itf; kernel = k, policy)
            correction = copy(raw[1])
            BI._sub_node_rule!(correction, P.points, P.weights, tsl[1], X, normals, k, policy)
            @test Matrix(C)[tsl[1], :] == correction
            node_rule = map(CartesianIndices(correction)) do ij
                i, j = Tuple(ij)
                t = tsl[1][i]
                d = X[:, t] - X[:, j]
                r = norm(d)
                r == 0 || r < policy.rcut ? 0.0 :
                    P.weights[j] * (k === :sl ? 1 / r : dot(N[:, t], d) / r^3) / (4π)
            end
            density = collect(range(0.5, 1.0; length = size(X, 2)))
            @test node_rule * density + correction * density ≈ raw[1] * density rtol = 1e-14
        end

        operator = dielectric_operator(itf; near = exact)
        @test operator.corrections isa BI.BlockCorrection
        @test operator.corrections * ones(size(X, 2)) ≈ near_corrections(exact, itf) * ones(size(X, 2))

        targets = hcat(X[:, 1], X[:, 2] + 1e-14 * N[:, 2], [0.4, 0.6, 0.4])
        σ = collect(range(0.5, 1.0; length = size(X, 2)))
        for scope in (:all, :gl, :none)
            ev = GCQPotential(; far = :direct, scope)
            replace = GCQPotential(; far = :direct, scope, summation = :replace)
            exact_ev = BI._ExactCurvedPotential(ev)
            exact_replace = BI._ExactCurvedPotential(replace)
            Xs, ow, _, _ = BI.near_potential_blocks(itf, targets; q = exact_ev)
            @test !isempty(ow[1])
            @test isempty(ow[2]) == (scope === :none)
            @test Xs[:, 2] == (scope === :none ? targets[:, 2] : X[:, 2])
            # Use a resolved off-surface height to keep the node-rule cancellation conditioned.
            A = potential_operator(exact_ev, itf, targets[:, [1, 3]])
            B = potential_operator(exact_replace, itf, targets[:, [1, 3]])
            @test A * σ ≈ B * σ rtol = 1e-14
        end

        shared = _cb_interface([P, P])
        _, ow, ts, rows = BI.near_potential_blocks(shared, X[:, 1:1];
            q = BI._ExactCurvedPotential(GCQPotential(far = :direct, summation = :replace)))
        @test getproperty.(ow[1], :panel) == [1, 2]
        @test ts == [[1], [1]]
        @test rows[1] == rows[2]
    end

    @test_throws ArgumentError potential_operator(GCQPotential(far = :direct, scope = :none), itf, X[:, 1:1])
    @test_throws ArgumentError potential_operator(GCQPotential(far = :direct, summation = :replace), itf, X[:, 1:1])
    @test_throws ArgumentError BI.near_potential_blocks(itf, X[:, 1:1]; q = GCQPotential(far = :direct))
end

@testset "An interior chart bulge can extend beyond the nodal enclosure" begin
    r = BI.gl_tensor_rule(4)
    arch(u, v) = (u, v, 160u * (1 - u) * v * (1 - v))
    P = CurvedPanel((0.0, 0.0, 0.0), arch, r, r)
    itf = _cb_interface([P])
    X = reshape(collect(arch(0.5, 0.5)), 3, 1)
    q = GCQPotential(far = :direct)
    p = BI._near_potential(itf, X, q; node_rule = false)
    @test p.tsl == [[1]]
    @test p.stats.self_rows == 1
    @test all(isfinite, p.blocks[1])
    B = reshape(p.blocks[1], 4, 4)
    @test norm(B - reverse(B; dims = 1), 1) <= 1e-12 * norm(B, 1)
    @test norm(B - reverse(B; dims = 2), 1) <= 1e-12 * norm(B, 1)
end

@testset "Far unowned targets bypass curved closest-point placement" begin
    calls = Ref(0)
    r = BI.gl_tensor_rule(4)
    P = CurvedPanel((0.0, 0.0, 0.0), (u, v) -> (u, v, (u^2 + v^2) / 8), r, r;
                    dmap = (u, v) -> (calls[] += 1; ((1, 0, u / 4), (0, 1, v / 4))))
    itf = _cb_interface([P])
    far = hcat(([100.0 + j, 3.0, 1.0] for j in 1:64)...)
    x = reshape(collect(P.lmap(0.5, 0.5)), 3, 1)
    q = GCQPotential(far = :direct)
    calls[] = 0
    @test BI._near_potential(itf, far, q; node_rule = false).tsl == [Int[]]
    @test calls[] == 0
    alone = BI._near_potential(itf, x, q; node_rule = false)
    batch = BI._near_potential(itf, hcat(x, far), q; node_rule = false)
    @test batch.tsl == alone.tsl == [[1]]
    @test batch.blocks == alone.blocks
end

@testset "Unowned Dᵀ contacts use the normal at the placed foot" begin
    r = BI.gl_tensor_rule(4)
    lmap(u, v) = (u, v, (u^2 + v^2) / 2)
    dmap(u, v) = ((one(u), zero(u), u), (zero(v), one(v), v))
    q = BI._ExactCurvedNear(GCQNearQuad(reuse = false))
    policy = BI._NodeRulePolicy(0.0)
    rows(itf, x, n) = BI._near_panel_blocks(itf, :dt, reshape(collect(x), 3, 1),
        reshape(collect(n), 3, 1), [BI._Owner[]]; q, policy, node_rule = false)
    reference = nothing
    for shift in (0.0, 10.0, 100.0, 1000.0)
        P = CurvedPanel((shift, shift, shift), lmap, r, r; dmap)
        itf = _cb_interface([P])
        u, v = 0.1, 0.1
        X = P.anchor .+ lmap(u, v)
        n = BI.curved_frame(P, u, v)[3]
        ts, B, st = rows(itf, X, n)
        @test ts == [[1]] && st.self_rows == 1
        reference === nothing && (reference = B[1])
        @test norm(B[1] - reference, 1) <= 1e-12 * norm(reference, 1)
        @test _cb_row_error(B[1], _CB_QUADRATIC_CONTACT_DT) <= 1e-12
        @test_throws ArgumentError rows(itf, X, (1.0, 0.0, 0.0))
    end

    # Two reflected quadratic graphs have the same cardinal rows on the crease.
    P = CurvedPanel((0.0, 0.0, 0.0), (u, v) -> (u, v, u / 2 + v^2 / 4), r, r)
    Q = CurvedPanel(P.anchor, (u, v) -> (-u, v, u / 2 + v^2 / 4), r, r; flip = true)
    itf = _cb_interface([P, Q])
    x = P.lmap(0.0, 0.43)
    n = BI.curved_frame(P, 0.0, 0.43)[3]
    ts, B, st = rows(itf, x, n)
    @test ts == [[1], [1]] && st.self_rows == 2
    @test norm(B[1] - B[2], 1) <= 1e-12 * norm(B[1], 1)
    for row in B
        @test _cb_row_error(row, _CB_CREASE_CONTACT_DT) <= 1e-12
    end
    @test_throws ArgumentError rows(itf, x, (0.0, 1.0, 0.0))
end

@testset "Curved seam targets and the self-rule domain" begin
    P = _cb_panel(4)
    a = BI.curved_lpoint(P, 1.0, 0.0)
    across(u, v) = P.lmap(1 + u, v) .- a
    across_tangents(u, v) = P.dmap(1 + u, v)
    Q = CurvedPanel(a, across, P.ru, P.rv; dmap = across_tangents)
    itf = _cb_interface([P, Q])
    X = reshape(collect(BI.curved_lpoint(P, 1.0, 0.43)), 3, 1)
    q = GCQPotential(far = :direct, η_gcq = 0.01)
    p = BI._near_potential(itf, X, q; node_rule = false)
    @test p.tsl == [[1], [1]]
    @test p.stats.self_rows == 2
    @test isempty(only(p.owners))
    gs = BI._CurvedGeom.(itf.panels)
    hb = BI._snap_floor(itf.panels)
    for (k, u) in ((1, 1.0), (2, 0.0))
        T = BI._panel_targets(itf.panels, gs, k, [1], p.Xs, nothing, p.owners, :sl; hon = hb)
        @test only(T.ur) == u
        @test all(iszero, T.w)
    end

    exact = BI._ExactCurvedNear(GCQNearQuad(η_gcq = 0.01))
    n = reshape(collect(BI.curved_frame(P, 1.0, 0.43)[3]), 3, 1)
    ts, blocks, stats = BI._near_panel_blocks(itf, :dt, X, n, p.owners; q = exact,
                                             policy = BI._NodeRulePolicy(0.0), node_rule = false)
    @test ts == [[1], [1]]
    @test stats.self_rows == 2
    @test all(B -> all(isfinite, B), blocks)

    rule = BI.gcq_tensor_rule(edge_gcq_rule(4.0, 1.0; tol = 1e-6))
    W = CurvedPanel(P.anchor, P.lmap, rule, P.rv; kind = :edge, dmap = P.dmap)
    weighted = _cb_interface([W])
    u = rule.segs[1][2] / 2
    x = reshape(collect(BI.curved_lpoint(W, u, 0.43)), 3, 1)
    @test_throws "weighted edge segment" BI._near_potential(weighted, x, GCQPotential(far = :direct))

    # The public coordinates round to a point on the weighted segment, while
    # the other panel's owner-local map carries a resolved positive height.
    shift = (1000.0, 1000.0, 1000.0)
    W = CurvedPanel(shift, P.lmap, rule, P.rv; kind = :edge, dmap = P.dmap)
    u0, v0 = rule.segs[1][2] / 2, P.rv.x[2]
    point = P.lmap(u0, v0)
    h = 1e-14
    other(u, v) = point .+ (u - P.ru.x[2], v - v0, h)
    R = CurvedPanel(shift, other, P.ru, P.rv)
    j = length(R.rv.x) + 2
    @test R.points[j] == shift .+ point
    ow = [[BI._owner_of(R, 2, j, length(R.rv.x))]]
    Xr = reshape(collect(R.points[j]), 3, 1)
    ts, B, st = BI._near_panel_blocks(_cb_interface([W, R]), :sl, Xr, nothing, ow;
        sources = [1], q, policy = BI._NodeRulePolicy(0.0), node_rule = false, hbox = BI._snap_floor([W, R]))
    @test ts[1] == [1] && st.self_rows == 0
    @test all(isfinite, B[1])
    @test _cb_row_error(B[1], _CB_WEIGHTED_GAP_SL) <= 1e-12

    V = CurvedPanel(P.anchor, P.lmap, P.ru, rule; kind = :edge, dmap = P.dmap)
    bad_v = _cb_interface([V])
    @test_throws "GCQ rules in v" near_corrections(BI._ExactCurvedNear(GCQNearQuad()), bad_v)
end

include("../fixtures/curved_near_rows.jl")
include("../fixtures/curved_near_stored_rows.jl")
isdefined(@__MODULE__, :lens_patches) || include("../shape/lens_patches.jl")

function _cb_oracle_groups()
    groups = [(_cb_interface([curved_near_polynomial_panel(order)]),
               filter(case -> case.p == order, CURVED_NEAR_GL_ROWS)) for order in (4, 8, 12)]
    lens = curved_gcq_mesh(CurvedGeometry(lens_patches(1.0, π / 3, π / 3, 4.0, 4.0, 1.0));
                           nlev = 0, n_quad = 8, tol = 1e-6).interface
    return [groups; [(lens, CURVED_NEAR_GCQ_ROWS)]]
end

function _cb_oracle_blocks(itf, cases, kernel; node_rule = false)
    pts, normals = BI._node_coords(itf)
    all_owners = BI._node_owners(itf)
    cols = BI.panel_column_ranges(itf)
    X = Matrix{Float64}(undef, 3, length(cases))
    N = similar(X)
    owners = [BI._Owner[] for _ in cases]
    for (i, case) in enumerate(cases)
        if case.owner == 0
            X[:, i] .= case.x
            N[:, i] .= case.normal
        else
            j = cols[case.owner][case.node]
            X[:, i] .= pts[:, j]
            N[:, i] .= normals[:, j]
            owners[i] = all_owners[j]
        end
    end
    q = BI._ExactCurvedNear(GCQNearQuad(reuse = false))
    sources = unique(case.source for case in cases)
    return BI._near_panel_blocks(itf, kernel, X, kernel === :dt ? N : nothing, owners;
        sources, q, policy = BI._NodeRulePolicy(0.0), node_rule)
end

@testset "Curved reference rows against independent quadrature" begin
    for (itf, cases) in _cb_oracle_groups(), kernel in (:dt, :sl)
        tsl, blocks, _ = _cb_oracle_blocks(itf, cases, kernel)
        for (i, case) in enumerate(cases)
            @testset "$(case.label), p$(case.p), h/D=$(case.height_ratio), $kernel" begin
                # Exact B10 rows integrate the stored source-relative target.
                oracle = case.positioned === nothing ? case :
                         getproperty(CURVED_NEAR_STORED_TARGET_ROWS, case.label).stored
                @test getproperty(oracle.order_delta, kernel) <= 2e-13
                k = case.source
                row = findfirst(==(i), tsl[k])
                @test row !== nothing
                if row !== nothing
                    reference = getproperty(oracle, kernel)
                    relative_error = sum(abs, view(blocks[k], row, :) - reference) / sum(abs, reference)
                    @test relative_error <= 1e-12
                end
            end
        end
    end
end
