# Self rows of the near traversal (src/kernel/near_self.jl): the single layer at a target on the panel itself (an own
# node, or an on-surface target of a TensorPanel), the owned-cell Duffy rectangle (duffy_rule) plus the walk of its
# complement with the batch. Against references independent of that code: a graded polar (Duffy) rule over the
# target's whole fine cell and tensor Gauss-Legendre quadtrees over every other cell, converged by doubling its orders
# (pns_self_ref!, below), and weighted_sl_big (near_reference.jl) inside the weighted edge segment. The metric is the
# plan's Global Constraints': cardinal max_j |Δ_j| / Σ_j |row_j|, with the floor 16 eps × max_j A_j / Σ_j |row_j|
# (A_j = ∫ |K φ_j|, from the reference).
using DielectricBIE
import DielectricBIE as DB
using LinearAlgebra, Random
using Test

include(joinpath(@__DIR__, "near_reference.jl"))
include(joinpath(@__DIR__, "..", "shape", "lens_patches.jl"))

const PNS_NOE = (NaN, NaN, NaN, NaN)

# (whether boxes and a rectangle tile [0, 1]² exactly: pnw_tiles of near_reference.jl)

# panels in their anchor frame: a rectangle Lu × Lv in a rotated frame, and a flat bilinear quadrilateral (c ≠ 0, in
# the plane of a and b, as a polyhedron panel's)
const PNS_Q = Matrix(qr([0.3 -1.1 0.7; 2.0 0.1 -0.4; 0.9 1.3 -2.2]).Q)
pns_rect_geom(Lu, Lv) = DB._AffineGeom((0.0, 0.0, 0.0), Tuple(Lu .* PNS_Q[:, 1]), Tuple(Lv .* PNS_Q[:, 2]), (0.0, 0.0, 0.0),
                                       hypot(Lu, Lv))
pns_inplane(x, y) = Tuple(x .* PNS_Q[:, 1] .+ y .* PNS_Q[:, 2])
pns_bilinear() = DB._AffineGeom((0.0, 0.0, 0.0), pns_inplane(0.3, 0.02), pns_inplane(0.05, 0.25), pns_inplane(0.04, -0.03), 0.45)

# a rule with the given fine segments whose nodes are the fine nodes (P the identity, weight s^pw): the densities
# s^pw × (a piecewise polynomial of degree nz - 1) are in its span exactly
function pns_rule(segs; nz = 14, pw = 0.0)
    z0, wz = DB.gausslegendre(nz)
    x = reduce(vcat, [sa .+ (sb - sa) .* (1 .+ z0) ./ 2 for (sa, sb) in segs])
    w = reduce(vcat, [(sb - sa) / 2 .* wz for (sa, sb) in segs])
    return DB.TensorRule1D(x, w, segs, z0, wz, Matrix(1.0I, length(x), length(x)), pw)
end
pns_dyadic(K) = vcat([(0.0, 2.0^-K)], [(2.0^-k, 2.0^(1 - k)) for k in K:-1:1])

# the corner rules of the triple junction (study 83), u and v the most unequal pair of a corner panel
function pns_tj_rules()
    boxes = [(center = (-129.453, 10.318, -132.0), Lx = 270.0, Ly = 270.0, Lz = 270.0),
             (center = (140.547, 10.318, -132.0), Lx = 270.0, Ly = 270.0, Lz = 270.0),
             (center = (5.547, 10.318, 7.5), Lx = 42.95357656, Ly = 44.06001031, Lz = 9.0)]
    m = DB.multi_dielectric_box3d_gcq(boxes, [11.9, 3.9, 2.4], 1.0; nlev = 0, n_quad = 12, tol = 1e-12)
    cs = [p for p in m.interface.panels if DB.is_gcq(p.ru) && DB.is_gcq(p.rv)]
    p = cs[argmax([abs(p.ru.pw - p.rv.pw) for p in cs])]
    return p.ru, p.rv
end

# every own node (u_i, v_j) of rules ru, rv as an owned target (node order (i - 1) n_v + j), its cell as a polyhedron
# panel's (no weighted segment)
function pns_owned(ru, rv)
    ur = [u for u in ru.x for v in rv.x]; vr = [v for u in ru.x for v in rv.x]
    cell = [(DB._self_seg(ru, u, false, 'u'), DB._self_seg(rv, v, false, 'v')) for (u, v) in zip(ur, vr)]
    return DB._NearTargets(ur, vr, zeros(3, length(ur)), nothing, cell, fill(PNS_NOE, length(ur)))
end

# the leaves of every target of T (excl set): target => boxes, walked in batches of 64 as the self rows walk them
function pns_leaves(g, ru, rv, T)
    L = Dict(t => DB._NearBox[] for t in eachindex(T.ur))
    for b in Iterators.partition(collect(eachindex(T.ur)), 64)
        DB._near_walk!((bx, far) -> foreach(t -> push!(L[t], bx), far), g, ru, rv, T, DB._NearWS(), collect(b),
                       DB._near_roots(ru, rv))
    end
    return L
end

# ---- the reference self row ----
# The single layer 1 / (4π r) at the point (u0, v0) of the affine panel g (rules ru, rv; the point in the fine cell
# (k, l), in no weighted edge segment), in the node basis (nb_u × nb_v), and A = ∫ |K φ_j| (the same layout):
# - the cell (k, l): the polar rule from the target to each of the cell's four sides, nρ Gauss-Legendre points along
#   each ray (the polar Jacobian cancels the 1/r: a polynomial times smooth factors along the ray) and, along the side,
#   nθ Gauss-Legendre points on every interval of a grading toward the target's foot: widths σ, 2σ, 4σ, … outward
#   from the foot (σ the target's distance from the side, in units of its length; the peak of 1/r along a near side has
#   width σ, and on [t* + d, t* + 2d] it is analytic in a Bernstein ellipse of parameter 3 + √8), at most 1/16;
# - every other cell: a quadtree of tensor boxes, a box a leaf once the target is 7 circumradii from its centre's image,
#   M-point Gauss-Legendre leaves (Gauss-Jacobi for the weight s^pw on a part of the weighted edge segment from 0) with
#   the segment's Lagrange basis; a whole cell 15 circumradii away by its own nodes when it has ≥ 12 (never the
#   weighted segment's, whose weights are interpolatory).
# Every separation is the bilinear map's step from the target (parameter offsets), never a difference of positions.
# Two orders at once (the cells by their own nodes are the same for both, computed once); the rows accumulate at the
# fine nodes' Lagrange bases, projected by the rules' P at the end; A from each leaf's node-basis values |P_kᵀ ℓ| and,
# on the cells by their own nodes, from |P| (the basis at a fine node is a row of P).
pns_step(g, u0, v0, du, dv) = du .* (g.a .+ v0 .* g.c) .+ dv .* (g.b .+ u0 .* g.c) .+ (du * dv) .* g.c
function pns_jac(g, u, v)
    p = g.a .+ v .* g.c; q = g.b .+ u .* g.c
    return hypot(p[2] * q[3] - p[3] * q[2], p[3] * q[1] - p[1] * q[3], p[1] * q[2] - p[2] * q[1])
end
pns_kern(g, u0, v0, du, dv) = pns_jac(g, u0 + du, v0 + dv) / (4π * sqrt(sum(abs2, pns_step(g, u0, v0, du, dv))))
pns_pw(r, x) = r.pw == 0 ? 1.0 : x^r.pw
pns_iu(r, k) = (k - 1) * length(r.z0) .+ (1:length(r.z0))

# the intervals of [0, 1] graded toward tc: widths σ, 2σ, 4σ, … outward, at most 1/16
function pns_graded(tc, σ)
    σ > 0 || error("pns_graded: the target lies on a side of its cell")
    out = Tuple{Float64, Float64}[]
    x = tc; h = σ
    while x < 1
        y = min(1.0, x + min(h, 1 / 16)); push!(out, (x, y)); x = y; h *= 2
    end
    x = tc; h = σ
    while x > 0
        y = max(0.0, x - min(h, 1 / 16)); push!(out, (y, x)); x = y; h *= 2
    end
    return out
end

# the blocks P_kᵀ (nb × nz) of a rule's matrix, one per fine segment
pns_pk(r) = [Matrix(r.P[pns_iu(r, k), :]') for k in eachindex(r.segs)]

# (a segment's Lagrange basis at coordinates τ ∈ [-1, 1]: near_reference.jl's own, _near_ref_lagrange! with the weights
# _near_ref_bw of the rule's nodes, never the rule's bw)

# M points of the part [xa, xb] of segment k of r, into δ, w, L: offsets from the target's coordinate x0, weights (with
# s^pw) and the segment's Lagrange basis at the points (nz × M; bw the reference's weights of r.z0)
function pns_leaf_rule!(δ, w, L, r, bw, k, xa, xb, x0, M)
    sa, sb = r.segs[k]
    jac = r.pw != 0 && sa == 0 && xa == 0
    z, wz = _near_ref_gq(M, jac ? r.pw : 0.0)::Tuple{Vector{Float64}, Vector{Float64}}   # (a global Dict's: typed here)
    τ = zeros(M)
    for q in 1:M
        d = (xb - xa) * (1 + z[q]) / 2
        δ[q] = (xa - x0) + d
        w[q] = jac ? (xb / 2)^(r.pw + 1) * wz[q] : (xb - xa) / 2 * wz[q] * pns_pw(r, xa + d)
        τ[q] = 2 * ((xa - sa) + d) / (sb - sa) - 1
    end
    return _near_ref_lagrange!(L, r.z0, bw, τ)
end

# The buffers of one task's references for rules ru, rv: the rows at the fine nodes of the cells by their own nodes
# (Fd, and |K| in Fa: order-independent, shared by the orders), of the rest per order (F1, F2), the polar rule's
# per-interval arrays (grown as needed), and the reference's barycentric weights of the two rules' nodes (bw)
pns_ws(ru, rv) = (n = (length(ru.segs) * length(ru.z0), length(rv.segs) * length(rv.z0));
                  (Fd = zeros(n), Fa = zeros(n), F = (zeros(n), zeros(n)), pol = Dict{Tuple{Symbol, Int, Int}, Matrix{Float64}}(),
                   bw = (_near_ref_bw(ru.z0), _near_ref_bw(rv.z0))))
pns_buf!(ws, key, m, n) = get!(() -> zeros(m, n), ws.pol, (key, m, n))

# The polar rule on the cell (k, l) at the orders (nρ, nθ), into F (and A = ∫ |K φ_j| unless nothing)
function pns_polar!(F, A, ws, g, ru, rv, u0, v0, k, l, nρ, nθ, pk)
    (sa, sb), (ta, tb) = ru.segs[k], rv.segs[l]
    zρ, wρ = DB.gausslegendre(nρ); ρs = (1 .+ zρ) ./ 2; wρ = wρ ./ 2
    zθ, wθ = DB.gausslegendre(nθ)
    yu = g.a .+ v0 .* g.c; yv = g.b .+ u0 .* g.c
    iu, iv = pns_iu(ru, k), pns_iu(rv, l)
    nzu, nzv, np = length(ru.z0), length(rv.z0), nρ * nθ
    Lu = pns_buf!(ws, :Lu, nzu, np); Lv = pns_buf!(ws, :Lv, nzv, np); CL = pns_buf!(ws, :CL, np, nzv)
    Eu = pns_buf!(ws, :Eu, size(ru.P, 2), np); Ev = pns_buf!(ws, :Ev, size(rv.P, 2), np)
    du = zeros(np); dv = zeros(np); c = zeros(np)
    corners = ((sa, ta), (sb, ta), (sb, tb), (sa, tb))
    for i in 1:4
        p, q = corners[i], corners[mod1(i + 1, 4)]
        p0 = (p[1] - u0, p[2] - v0); e = (q[1] - p[1], q[2] - p[2])
        det = abs(p0[1] * e[2] - p0[2] * e[1])
        P0 = p0[1] .* yu .+ p0[2] .* yv; E = e[1] .* yu .+ e[2] .* yv
        tc = clamp(-dot(P0, E) / dot(E, E), 0.0, 1.0)
        for (x1, x2) in pns_graded(tc, norm(P0 .+ tc .* E) / norm(E))
            n = 0
            for j in 1:nθ, m in 1:nρ
                tj = x1 + (x2 - x1) * (1 + zθ[j]) / 2
                n += 1
                du[n] = ρs[m] * (p0[1] + tj * e[1]); dv[n] = ρs[m] * (p0[2] + tj * e[2])
                c[n] = wρ[m] * ρs[m] * (x2 - x1) / 2 * wθ[j] * det * pns_kern(g, u0, v0, du[n], dv[n]) *
                       pns_pw(ru, u0 + du[n]) * pns_pw(rv, v0 + dv[n])
            end
            _near_ref_lagrange!(Lu, ru.z0, ws.bw[1], 2 .* ((u0 - sa) .+ du) ./ (sb - sa) .- 1)
            _near_ref_lagrange!(Lv, rv.z0, ws.bw[2], 2 .* ((v0 - ta) .+ dv) ./ (tb - ta) .- 1)
            CL .= c .* Lv'
            mul!(view(F, iu, iv), Lu, CL, 1.0, 1.0)
            if A !== nothing
                mul!(Eu, pk[1][k], Lu); mul!(Ev, pk[2][l], Lv)
                Eu .= abs.(Eu); Ev .= abs.(Ev) .* abs.(c')
                mul!(A, Eu, transpose(Ev), 1.0, 1.0)
            end
        end
    end
end

# The other cell (ku, kv): its own nodes when far (into ws.Fd, ws.Fa: order-independent), else a quadtree of M-point
# leaves per order (orders[o] = (M, nρ, nθ)) into ws.F[o]; A the last order's
function pns_cell!(ws, A, g, ru, rv, u0, v0, ku, kv, orders, pk)
    (sa, sb), (ta, tb) = ru.segs[ku], rv.segs[kv]
    iu, iv = pns_iu(ru, ku), pns_iu(rv, kv)
    wtd(r, k) = r.pw != 0 && r.segs[k][1] == 0
    own = length(ru.z0) >= 12 && length(rv.z0) >= 12 && !wtd(ru, ku) && !wtd(rv, kv)
    stack = [(sa, sb, ta, tb, 0)]
    while !isempty(stack)
        ua, ub, va, vb, depth = pop!(stack)
        uc = (ua + ub) / 2; vc = (va + vb) / 2
        rad = maximum(sqrt(sum(abs2, pns_step(g, uc, vc, x - uc, y - vc))) for x in (ua, ub), y in (va, vb))
        d = sqrt(sum(abs2, pns_step(g, u0, v0, uc - u0, vc - v0)))
        if depth == 0 && own && d >= 15 * rad
            @inbounds for b in eachindex(iv), a in eachindex(iu)
                K = pns_kern(g, u0, v0, ru.fx[a, ku] - u0, rv.fx[b, kv] - v0) * ru.fw[a, ku] * rv.fw[b, kv]
                ws.Fd[iu[a], iv[b]] += K; ws.Fa[iu[a], iv[b]] += abs(K)
            end
        elseif d >= 7 * rad || depth >= 200
            nzu, nzv, nbu, nbv = length(ru.z0), length(rv.z0), size(ru.P, 2), size(rv.P, 2)
            for (o, (M, _, _)) in enumerate(orders)
                δu = pns_buf!(ws, :δu, M, 1); wu = pns_buf!(ws, :wu, M, 1); Lu = pns_buf!(ws, :Lu, nzu, M)
                δv = pns_buf!(ws, :δv, M, 1); wv = pns_buf!(ws, :wv, M, 1); Lv = pns_buf!(ws, :Lv, nzv, M)
                pns_leaf_rule!(δu, wu, Lu, ru, ws.bw[1], ku, ua, ub, u0, M)
                pns_leaf_rule!(δv, wv, Lv, rv, ws.bw[2], kv, va, vb, v0, M)
                K = pns_buf!(ws, :K, M, M); LK = pns_buf!(ws, :LK, nzu, M)
                for j in 1:M, i in 1:M
                    K[i, j] = pns_kern(g, u0, v0, δu[i], δv[j]) * wu[i] * wv[j]
                end
                mul!(LK, Lu, K)
                mul!(view(ws.F[o], iu, iv), LK, transpose(Lv), 1.0, 1.0)
                if o == length(orders)
                    Eu = pns_buf!(ws, :Eu, nbu, M); Ev = pns_buf!(ws, :Ev, nbv, M); EK = pns_buf!(ws, :EK, nbu, M)
                    mul!(Eu, pk[1][ku], Lu); mul!(Ev, pk[2][kv], Lv)
                    Eu .= abs.(Eu); Ev .= abs.(Ev); K .= abs.(K)
                    mul!(EK, Eu, K)
                    mul!(A, EK, transpose(Ev), 1.0, 1.0)
                end
            end
        else
            lu = sqrt(sum(abs2, pns_step(g, ua, vc, ub - ua, 0.0))); lv = sqrt(sum(abs2, pns_step(g, uc, va, 0.0, vb - va)))
            us = lv > 2lu ? ((ua, ub),) : ((ua, uc), (uc, ub))
            vs = lu > 2lv ? ((va, vb),) : ((va, vc), (vc, vb))
            for (a1, b1) in us, (a2, b2) in vs
                push!(stack, (a1, b1, a2, b2, depth + 1))
            end
        end
    end
end

"""
The reference self rows (nb_u × nb_v) of the point (u0, v0) in the cell (k, l) at the orders (M, nρ, nθ) of `orders`
(see above), and A = ∫ |K φ_j| at the last; `ws` one task's buffers (pns_ws), `pk` the rules' blocks (pns_pk).
"""
function pns_self_ref!(ws, g, ru, rv, u0, v0, k, l, pk; orders = ((12, 24, 16), (24, 48, 32)))
    fill!(ws.Fd, 0.0); fill!(ws.Fa, 0.0); foreach(F -> fill!(F, 0.0), ws.F)
    A = zeros(size(ru.P, 2), size(rv.P, 2))
    for (o, (_, nρ, nθ)) in enumerate(orders)
        pns_polar!(ws.F[o], o == length(orders) ? A : nothing, ws, g, ru, rv, u0, v0, k, l, nρ, nθ, pk)
    end
    for ku in eachindex(ru.segs), kv in eachindex(rv.segs)
        (ku, kv) == (k, l) || pns_cell!(ws, A, g, ru, rv, u0, v0, ku, kv, orders, pk)
    end
    rows = [ru.P' * (ws.Fd .+ ws.F[o]) * rv.P for o in eachindex(orders)]
    return rows, A .+ abs.(ru.P)' * ws.Fa * abs.(rv.P)
end

# ---- tests ----

# duffy_rule as 84b58b1 wrote it out in one function (corners, det, the side's sinh map, the ray points), independently
# of the pieces kernel/duffy.jl now shares with the self rows: the rule's points and weights before they were shared
function pns_duffy_rule_ref(c, rect, G; nρ = DB.DUFFY_NRHO, nside = DB.DUFFY_NSIDE)
    ua, ub, va, vb = rect; E, F, Gg = G
    ρ, wρ = DB._duffy_gl(nρ); τ1, wτ1 = DB._duffy_gl(nside); τ2, wτ2 = DB._duffy_gl(2nside)
    corners = ((ua, va), (ub, va), (ub, vb), (ua, vb))
    du = Float64[]; dv = Float64[]; w = Float64[]
    for i in 1:4
        p = corners[i]; q = corners[mod1(i + 1, 4)]
        p0 = (p[1] - c[1], p[2] - c[2]); e = (q[1] - p[1], q[2] - p[2])
        det = abs(p0[1] * e[2] - p0[2] * e[1])
        det == 0 && continue
        A = E * e[1]^2 + 2F * e[1] * e[2] + Gg * e[2]^2
        B = E * p0[1] * e[1] + F * (p0[1] * e[2] + p0[2] * e[1]) + Gg * p0[2] * e[2]
        tstar = -B / A; s = sqrt(E * Gg - F^2) * det / A
        τ, wτ = s < DB.DUFFY_NEAR && 0 < tstar < 1 ? (τ2, wτ2) : (τ1, wτ1)
        a, b = asinh(-tstar / s), asinh((1 - tstar) / s)
        for (τj, wτj) in zip(τ, wτ)
            x = a + (b - a) * τj
            tj = tstar + s * sinh(x); wj = wτj * (b - a) * s * cosh(x)
            dzu = p0[1] + tj * e[1]; dzv = p0[2] + tj * e[2]
            for (ρk, wk) in zip(ρ, wρ)
                push!(du, ρk * dzu); push!(dv, ρk * dzv); push!(w, wk * wj * ρk * det)
            end
        end
    end
    return du, dv, w
end

@testset "duffy_rule_triangles: duffy_rule and the self rows' triangle-wise rule have the same points and weights" begin
    # targets inside, near a side (2 nside points there), on a side (no triangle there), at a corner; metrics with F ≠ 0
    for (c, rect, G, kw) in (((0.3, 0.5), (0.0, 1.0, 0.0, 1.0), (1.0, 0.0, 1.0), (;)),
                             ((1e-9, 0.5), (0.0, 1.0, 0.25, 0.75), (4.0, 0.3, 1.0), (; nρ = 20)),
                             ((0.7, 0.01), (0.6, 0.8, 0.0, 0.3), (2.0, -0.1, 0.5), (; nρ = 8, nside = 8)),
                             ((0.0, 0.4), (0.0, 1.0, 0.0, 1.0), (1.0, 0.2, 2.0), (; nρ = 20)),
                             ((0.6, 0.8), (0.6, 0.9, 0.8, 1.0), (1.0, 0.0, 1.0), (;)))
        nρ = get(kw, :nρ, DB.DUFFY_NRHO); nside = get(kw, :nside, DB.DUFFY_NSIDE)
        r = DB.duffy_rule(c, rect, G; kw...)
        @test r == pns_duffy_rule_ref(c, rect, G; nρ, nside)
        # the rule as _self_duffy! and _self_triangle! form it, triangle by triangle: the radial direction's offset ρ p0_q
        # (once per radial point), the side points and the ray points by the shared pieces
        ρ, wρ = DB._duffy_gl(nρ)
        du = Float64[]; dv = Float64[]; w = Float64[]; radial = true
        for i in 1:4
            p0, e, det, map, (τ, wτ) = DB._duffy_triangle(c, rect, G, i, nside)
            det == 0 && continue
            alongu = e[2] == 0
            for j in eachindex(τ)
                dzu, dzv, wj = DB._duffy_side_point(p0, e, map, τ[j], wτ[j])
                for m in eachindex(ρ)
                    x, y, wk = DB._duffy_ray_point(dzu, dzv, wj, det, ρ[m], wρ[m])
                    qx, qy, _ = DB._duffy_ray_point(p0[1], p0[2], 0.0, det, ρ[m], wρ[m])
                    radial &= alongu ? y == qy : x == qx
                    push!(du, x); push!(dv, y); push!(w, wk)
                end
            end
        end
        @test radial && (du, dv, w) == r
    end
end

@testset "self_region_contained: the rectangle in the owned cell; it and its complement's leaves tile [0, 1]²" begin
    gl = DB.gl_tensor_rule(8)
    gcq = DB.gcq_tensor_rule(edge_gcq_rule(11.9, 1.0; tol = 1e-12))
    tju, tjv = pns_tj_rules()
    cases = [("GL×GL 1:1", pns_rect_geom(1.0, 1.0), gl, gl),
             ("GL×GL 1e3:1", pns_rect_geom(1e3, 1.0), gl, gl), ("GL×GL 1:1e3", pns_rect_geom(1.0, 1e3), gl, gl),
             ("GL×GL 1e6:1", pns_rect_geom(1e6, 1.0), gl, gl), ("GL×GL 1:1e6", pns_rect_geom(1.0, 1e6), gl, gl),
             ("GCQ×GL", pns_rect_geom(4.0, 0.1), gcq, gl),                  # cells longer in u far from the edge, in v near it
             ("GCQ×GCQ bilinear", pns_bilinear(), tju, tjv)]
    longer_u = 0.0; longer_v = 0.0                                         # the largest aspects met, each way
    for (name, g, ru, rv) in cases
        T = pns_owned(ru, rv)
        for t in eachindex(T.ur)
            k, l = T.cell[t]; u0, v0 = T.ur[t], T.vr[t]
            (sa, sb), (ta, tb) = ru.segs[k], rv.segs[l]
            rect, G = DB._self_region(g, ru, rv, k, l, u0, v0)
            T.excl[t] = rect
            # G, the first fundamental form at the target, against unit steps of the point map (exact differences of a
            # bilinear map, but for the rounding δ of the points)
            y0 = DB._point(g, u0, v0); yu = DB._point(g, u0 + 1, v0) .- y0; yv = DB._point(g, u0, v0 + 1) .- y0
            δ = 16 * eps() * max(norm(y0), norm(yu .+ y0), norm(yv .+ y0))
            Gfd = (dot(yu, yu), dot(yu, yv), dot(yv, yv))
            bound = (2 * norm(yu), norm(yu) + norm(yv), 2 * norm(yv)) .* δ .+ δ^2
            # the physically shorter side of the cell whole; along the other an interval as long, centred on the target
            # and clipped to the cell
            Lu, Lv = (sb - sa) * sqrt(G[1]), (tb - ta) * sqrt(G[3])
            longer_u = max(longer_u, Lu / Lv); longer_v = max(longer_v, Lv / Lu)
            shape = if (sb - sa)^2 * G[1] <= (tb - ta)^2 * G[3]           # (as compared there: a square cell's tie)
                h = Lu / sqrt(G[3]) / 2
                (rect[1], rect[2]) == (sa, sb) && isapprox(rect[3], max(ta, v0 - h); atol = 4eps(tb)) &&
                    isapprox(rect[4], min(tb, v0 + h); atol = 4eps(tb))
            else
                h = Lv / sqrt(G[1]) / 2
                (rect[3], rect[4]) == (ta, tb) && isapprox(rect[1], max(sa, u0 - h); atol = 4eps(sb)) &&
                    isapprox(rect[2], min(sb, u0 + h); atol = 4eps(sb))
            end
            @testset let node = (name, t, u0, v0)                          # (a failure names its node)
                # in the cell, around the target, positive widths
                @test sa <= rect[1] <= u0 <= rect[2] <= sb && ta <= rect[3] <= v0 <= rect[4] <= tb
                @test rect[1] < rect[2] && rect[3] < rect[4]
                @test all(abs.(G .- Gfd) .<= bound)
                @test shape
            end
        end
        L = pns_leaves(g, ru, rv, T)
        @test all(t -> pnw_tiles(L[t], T.excl[t]), eachindex(T.ur))
    end
    @test longer_u >= 0.99e6 && longer_v >= 0.99e6                          # 1e6 in the rotated frame's rounding
end

@testset "self_vs_converged_duffy: every owned node's row against a graded-Duffy reference converged by doubling" begin
    gcq = DB.gcq_tensor_rule(edge_gcq_rule(11.9, 1.0; tol = 1e-12))
    tju, tjv = pns_tj_rules()
    # GCQ × GL(n_quad) edge panels (a rotated rectangle), and the triple junction's most unequal corner rules on a
    # bilinear panel (their rules do not depend on n_quad)
    cases = [("GCQ×GL($n)", pns_rect_geom(0.25, 0.5), gcq, DB.gl_tensor_rule(n)) for n in (8, 10, 12)]
    push!(cases, ("GCQ×GCQ (triple junction, unequal), bilinear", pns_bilinear(), tju, tjv))
    for (name, g, ru, rv) in cases
        T = pns_owned(ru, rv); nt = length(T.ur)
        R = zeros(size(ru.P, 2), nt, size(rv.P, 2))
        DB._self_rows!(R, g, ru, rv, T, DB._NearWS())
        conv = zeros(nt); card = zeros(nt); floor = zeros(nt)
        pk = (pns_pk(ru), pns_pk(rv))
        foreach(((M, pw),) -> _near_ref_gq(M, pw), Iterators.product((12, 24), (0.0, ru.pw, rv.pw)))   # (its cache: not from threads)
        @sync for ch in Iterators.partition(1:nt, cld(nt, 2 * Threads.nthreads()))
            Threads.@spawn begin
                ws = pns_ws(ru, rv)                                                 # one task's buffers
                for t in ch
                    k, l = T.cell[t]
                    (r1, r2), A = pns_self_ref!(ws, g, ru, rv, T.ur[t], T.vr[t], k, l, pk)
                    s = sum(abs, r2)
                    conv[t] = maximum(abs, r1 .- r2) / s
                    card[t] = maximum(abs, R[:, t, :] .- r2) / s
                    floor[t] = 16 * eps() * maximum(A) / s
                end
            end
        end
        @test maximum(conv) <= 1e-14
        @test all(card .<= 1e-12 .+ floor)
    end
end

@testset "self_batch_independent: an owned row alone, in batches of 64, permuted" begin
    rng = MersenneTwister(15)
    gcq = DB.gcq_tensor_rule(edge_gcq_rule(11.9, 1.0; tol = 1e-12))
    tju, tjv = pns_tj_rules()
    for (g, ru, rv) in ((pns_rect_geom(0.25, 0.5), gcq, DB.gl_tensor_rule(10)), (pns_bilinear(), tju, tjv))
        T = pns_owned(ru, rv); nt = length(T.ur)
        nbu, nbv = size(ru.P, 2), size(rv.P, 2)
        ws = DB._NearWS()
        Rb = DB._self_rows!(zeros(nbu, nt, nbv), g, ru, rv, T, ws)
        Rp = DB._self_rows!(zeros(nbu, nt, nbv), g, ru, rv, T, ws; tix = randperm(rng, nt))
        Ra = zeros(nbu, nt, nbv)
        for t in 1:nt
            DB._self_rows!(Ra, g, ru, rv, T, ws; tix = [t])
        end
        dev(R) = maximum(t -> maximum(abs, R[:, t, :] .- Ra[:, t, :]) / sum(abs, Ra[:, t, :]), 1:nt)
        @test dev(Rb) <= 4 * eps() && dev(Rp) <= 4 * eps()
        # the leaves: a target's in its batch (its Duffy rectangle its exclusion, as _self_rows! walks it) are its leaves
        # alone
        for t in 1:nt
            T.excl[t] = DB._self_region(g, ru, rv, T.cell[t]..., T.ur[t], T.vr[t])[1]
        end
        key(b) = (b.ku, b.ua, b.ub, b.kv, b.va, b.vb, b.ou, b.ov, b.depth, b.ref)
        Lb = pns_leaves(g, ru, rv, T)
        same = true
        for t in 1:7:nt
            L1 = DB._NearBox[]
            DB._near_walk!((bx, far) -> (t in far && push!(L1, bx)), g, ru, rv, T, ws, [t], DB._near_roots(ru, rv))
            same &= sort(key.(L1)) == sort(key.(Lb[t]))
        end
        @test same
    end
end

@testset "self_weighted_segment_error: no self row in the weighted edge segment of a polyhedron or curved panel" begin
    # an octahedron (polyhedron_mesh, GCQ × GCQ corners) and the lens (curved_gcq_mesh): panels with a weighted GCQ rule
    # in u; their own nodes all have cells (none lies in the weighted segment)
    V = [1.0 -1.0 0.0 0.0 0.0 0.0; 0.0 0.0 1.0 -1.0 0.0 0.0; 0.0 0.0 0.0 0.0 1.0 -1.0]   # centred at 0
    F = reduce(hcat, [dot(cross(V[:, t[2]] .- V[:, t[1]], V[:, t[3]] .- V[:, t[1]]), V[:, t[1]]) > 0 ? t : [t[1], t[3], t[2]]
                      for t in ([i, j, k] for i in (1, 2), j in (3, 4), k in (5, 6))])
    F, _ = orient_outward(V, F)
    patches, quads = polyhedron_patches(V, F; eps_in = 2.0)
    poly, _, _ = polyhedron_mesh(CurvedGeometry(patches), quads; nlev = 1, n_quad = 6, tol = 1e-8, corner = :gcq)
    lens = curved_gcq_mesh(CurvedGeometry(lens_patches(1.0, π / 3, π / 3, 4.0, 4.0, 1.0)); nlev = 0, n_quad = 8, tol = 1e-6)
    for itf in (poly, lens.interface)
        P = itf.panels[findfirst(p -> DB.is_gcq(p.ru) && p.ru.pw != 0, itf.panels)]
        s1 = P.ru.segs[1][2]
        for u0 in (s1 / 2, 0.0, s1 * (1 - eps()))
            err = try
                DB._self_cell(P, u0, P.rv.x[1]); nothing
            catch e
                e
            end
            @test err isa ArgumentError && occursin("weighted edge segment", err.msg)
        end
        @test DB._self_cell(P, s1, P.rv.x[1])[1] == 2                      # segment 2 starts at s1
        T = DB._self_targets(P)
        @test length(T.ur) == length(P.ru.x) * length(P.rv.x) && all(c -> c[1] > 1, T.cell)
    end
    # a TensorPanel accepts a positive u0 in the weighted segment, not the edge u = 0 itself
    ru = pns_rule(pns_dyadic(20); pw = -0.6); gl = DB.gl_tensor_rule(8)
    Pt = TensorPanel((0.0, 0.0, 1.0), (0.1, 0.3, 0.7), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.25, 0.5, ru, gl, :edge, 1)
    @test DB._self_cell(Pt, ru.segs[1][2] / 3, 0.4) == (1, 1)
    @test_throws ArgumentError DB._self_cell(Pt, 0.0, 0.4)
end

@testset "self_tensor_weighted_interior: TensorPanel targets inside the weighted edge segment vs weighted_sl_big" begin
    gl = DB.gl_tensor_rule(8)
    for pw in (-0.6, -0.9)
        ru = pns_rule(pns_dyadic(30); pw)                                  # the densities u^pw and u^pw v exactly in its span
        Lu, Lv = 0.25, 0.5
        P = TensorPanel((0.0, 0.0, 1.0), (0.1, 0.3, 0.7), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), Lu, Lv, ru, gl, :edge, 1)
        g = DB._near_geom(P)
        s1 = ru.segs[1][2]
        specs = [(s1 / 4, 0.37), (3s1 / 4, 0.37), (s1 / 4, gl.x[1]), (3s1 / 4, 0.5)]
        nt = length(specs)
        cells = [DB._self_cell(P, u, v) for (u, v) in specs]
        T = DB._NearTargets(first.(specs), last.(specs), zeros(3, nt), nothing, cells, fill(PNS_NOE, nt))
        R = DB._self_rows!(zeros(size(ru.P, 2), nt, size(gl.P, 2)), g, ru, gl, T, DB._NearWS())
        for (t, (u0, v0)) in enumerate(specs)
            # the rectangle keeps u0/2 from the edge, inside the weighted segment
            e = DB._self_region(g, ru, gl, cells[t]..., u0, v0)[1]
            @test cells[t][1] == 1 && u0 / 2 <= e[1] < u0 < e[2] <= min(s1, 3u0 / 2)
            x = (u0 * Lu, v0 * Lv, 0.0)
            for q in (0, 1)
                σ = [q == 0 ? 1.0 : v for u in ru.x for v in gl.x]
                ref = weighted_sl_big(x, Lu, Lv, pw; q)
                val = dot(vec(permutedims(R[:, t, :])), σ)
                @test abs(val - ref) / abs(ref) <= 1e-12
            end
        end
    end
end

@testset "self_rows_leave_targets: ordinary rows after a self call, also one that throws, on the same T and workspace" begin
    # _self_rows! walks with each owned target's Duffy rectangle as its exclusion. A later _near_rows! on the same targets
    # must see none (else it silently drops the rectangles): its single-layer and Dᵀ rows on the T and the workspace of
    # a self call equal those on fresh inputs, bit for bit, after a call that returns, one whose walk throws (a target on
    # a leaf point) and one that throws before it (an owned target off the panel, after valid ones)
    gq = DB.gcq_tensor_rule(edge_gcq_rule(11.9, 1.0; tol = 1e-12)); gl = DB.gl_tensor_rule(8)
    # a bilinear panel out of the plane of a and b: Dᵀ at an own node (normal the surface's) is weakly singular
    g = DB._AffineGeom((0.1, 0.2, 0.3), (1.0, 0.1, 0.0), (0.2, 0.9, 0.1), (0.05, -0.03, 0.02), 1.5)
    nrm(u, v) = normalize(cross(collect(g.a .+ v .* g.c), collect(g.b .+ u .* g.c)))
    nbu, nbv = size(gq.P, 2), size(gl.P, 2)
    # own nodes (near the edge, mid-panel, at the far end; cells as _self_cell gives them), then off-surface targets
    own = [(gq.x[i], gl.x[j]) for i in (1, 9, length(gq.x)) for j in (1, 4, 8)]
    off = [(0.3, 0.7, 1e-3), (0.0, 0.4, 1e-9), (0.5, 0.5, 0.4)]
    function targets(extra = ())
        sp = [[(u, v, (0.0, 0.0, 0.0), (DB._self_seg(gq, u, false, 'u'), DB._self_seg(gl, v, false, 'v'))) for (u, v) in own];
              [(u, v, Tuple(h .* nrm(u, v)), (0, 0)) for (u, v, h) in off]; collect(extra)]
        n = length(sp)
        return DB._NearTargets(first.(sp), [s[2] for s in sp], reduce(hcat, [collect(s[3]) for s in sp]),
                               reduce(hcat, [nrm(s[1], s[2]) for s in sp]), [s[4] for s in sp], fill(PNS_NOE, n))
    end
    ordinary(T, ws, tix) = (DB._near_rows!(zeros(nbu, length(T.ur), nbv), g, gq, gl, T, ws, Val(:sl); tix),
                            DB._near_rows!(zeros(nbu, length(T.ur), nbv), g, gq, gl, T, ws, Val(:dt); tix))
    nt = length(own) + length(off)
    # (1) a call that returns
    T = targets(); Tf = deepcopy(T); ws = DB._NearWS()
    DB._self_rows!(zeros(nbu, nt, nbv), g, gq, gl, T, ws)
    @test isequal(T.excl, Tf.excl)
    same = ordinary(T, ws, collect(1:nt)) == ordinary(Tf, DB._NearWS(), collect(1:nt)); @test same
    # (2) the walk throws: one more target on a point of the root leaf (max_depth = 0), after the owned ones' boxes
    root = DB._near_roots(gq, gl)[1]; wsp = DB._NearWS()
    pu = DB._near_dir_map!(wsp.u, gq, DB._tensor_near_tables(gq), root.ku, root.ou, root.ua, root.ub)[1]
    pv = DB._near_dir_map!(wsp.v, gl, DB._tensor_near_tables(gl), root.kv, root.ov, root.va, root.vb)[1]
    T = targets([(root.ua + pu[5], root.va + pv[3], (0.0, 0.0, 0.0), (0, 0))]); Tf = deepcopy(T); ws = DB._NearWS()
    err = try
        DB._self_rows!(zeros(nbu, nt + 1, nbv), g, gq, gl, T, ws; max_depth = 0, panel = 4); nothing
    catch e
        e
    end
    @test err isa ErrorException && occursin("target $(nt + 1) on a leaf point of panel 4", err.msg)
    @test isequal(T.excl, Tf.excl)
    same = ordinary(T, ws, collect(1:nt)) == ordinary(Tf, DB._NearWS(), collect(1:nt)); @test same
    # (3) an owned target off the panel, last: an ArgumentError before the walk
    T = targets([(0.5, 0.5, (0.0, 0.0, 1e-3), (DB._self_seg(gq, 0.5, false, 'u'), 1))]); Tf = deepcopy(T); ws = DB._NearWS()
    @test_throws ArgumentError DB._self_rows!(zeros(nbu, nt + 1, nbv), g, gq, gl, T, ws)
    @test isequal(T.excl, Tf.excl)
    same = ordinary(T, ws, collect(1:nt)) == ordinary(Tf, DB._NearWS(), collect(1:nt)); @test same
end

@testset "self_region_no_width: a Duffy rectangle narrower than its parameters' ulp is an ArgumentError" begin
    # A TensorPanel target at u0 = 2^-60 in the weighted edge segment (pw = -0.6): its span [u0/2, 3u0/2] the shorter
    # side, whole, and along v an interval as long physically, v0 ± 2^-63 around v0 = 0.625: below eps(0.625), no width
    # (a relative representation of the rectangle is Phase 4's, for such on-surface targets)
    ru = pns_rule(pns_dyadic(30); pw = -0.6); gl = DB.gl_tensor_rule(8)
    P = TensorPanel((0.0, 0.0, 1.0), (0.1, 0.3, 0.7), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.25, 0.5, ru, gl, :edge, 1)
    g = DB._near_geom(P)
    u0, v0 = 2.0^-60, 0.625
    k, l = DB._self_cell(P, u0, v0)
    @test (k, l) == (1, 1)
    err = try
        DB._self_region(g, ru, gl, k, l, u0, v0); nothing
    catch e
        e
    end
    @test err isa ArgumentError && occursin("has no width", err.msg)
    # through _self_rows!: the same error, T as it was
    T = DB._NearTargets([u0], [v0], zeros(3, 1), nothing, [(k, l)], [PNS_NOE])
    err = try
        DB._self_rows!(zeros(size(ru.P, 2), 1, size(gl.P, 2)), g, ru, gl, T, DB._NearWS()); nothing
    catch e
        e
    end
    @test err isa ArgumentError && occursin("has no width", err.msg)
    @test isequal(T.excl, [PNS_NOE])
end

# ---- The Duffy contraction ----
# 486cac3's point-by-point contraction of the Duffy rectangle (duffy_rule's points, both cell bases at every point, M by
# BLAS over blocks of 256 points, then P_kᵀ M P_l): the rows before the triangle-wise one, R[:, t, :] += the rectangle
function pns_duffy_points!(R, g, ru, rv, t, u0, v0, k, l, rect, G)
    nzu, nzv = length(ru.z0), length(rv.z0)
    du, dv, w = DB.duffy_rule((u0, v0), rect, G; nρ = DB._self_nrho(ru, rv))
    (sa, sb), (ta, tb) = ru.segs[k], rv.segs[l]
    J0 = g.c == (0.0, 0.0, 0.0) ? DB._jac(g, 0.0, 0.0) : NaN
    Bu = zeros(nzu, length(w)); Bv = zeros(nzv, length(w))
    for i in eachindex(w)
        u = u0 + du[i]; v = v0 + dv[i]
        f = w[i] * (isnan(J0) ? DB._jac(g, u, v) : J0) / (4π * DB._norm3(DB._step(g, u0, v0, du[i], dv[i])))
        ru.pw == 0 || (f *= u^ru.pw)
        rv.pw == 0 || (f *= v^rv.pw)
        fu = f / DB._barycentric!(view(Bu, :, i), ru.z0, ru.bw, 2 * ((u0 - sa) + du[i]) / (sb - sa) - 1)
        fv = 1 / DB._barycentric!(view(Bv, :, i), rv.z0, rv.bw, 2 * ((v0 - ta) + dv[i]) / (tb - ta) - 1)
        Bu[:, i] .*= fu; Bv[:, i] .*= fv
    end
    tu, tv = DB._tensor_near_tables(ru), DB._tensor_near_tables(rv)
    R[:, t, :] .+= tu.pk[k] * (Bu * Bv') * tv.pk[l]'
    return R
end

# a cube (square faces, one bilinear quadrilateral per face corner: c = 0) and the octahedron (c ≠ 0), meshed
function pns_poly(name; nlev)
    if name == :cube
        V = reduce(hcat, [[x, y, z] for z in (-0.5, 0.5) for y in (-0.5, 0.5) for x in (-0.5, 0.5)])
        quads = DB.BilinearQuad[]
        for d in 1:3, s in (-1, 1)
            p, q = mod1(d + 1, 3), mod1(d + 2, 3)
            pt(a, b) = (x = zeros(3); x[d] = s / 2; x[p] = a / 2; x[q] = b / 2; findfirst(j -> V[:, j] == x, axes(V, 2)))
            f = [pt(-1, -1), pt(1, -1), pt(1, 1), pt(-1, 1)]
            s > 0 || reverse!(f)
            for a in eachindex(f)
                i, j, kk = f[a], f[mod1(a + 1, 4)], f[mod1(a - 1, 4)]
                c = V[:, i]; A = (V[:, j] .- c) ./ 2; B = (V[:, kk] .- c) ./ 2; gc = vec(sum(V[:, f], dims = 2)) ./ 4
                push!(quads, DB.BilinearQuad(Tuple(c), Tuple(A), Tuple(B), Tuple(gc .- c .- A .- B)))
            end
        end
        patches = [SurfacePatch(qq; eps_in = Inf, eps_out = 1.0) for qq in quads]
    else
        V = [1.0 -1.0 0.0 0.0 0.0 0.0; 0.0 0.0 1.0 -1.0 0.0 0.0; 0.0 0.0 0.0 0.0 1.0 -1.0]
        F = reduce(hcat, [dot(cross(V[:, t[2]] .- V[:, t[1]], V[:, t[3]] .- V[:, t[1]]), V[:, t[1]]) > 0 ? t : [t[1], t[3], t[2]]
                          for t in ([i, j, k] for i in (1, 2), j in (3, 4), k in (5, 6))])
        F, _ = orient_outward(V, F)
        patches, quads = polyhedron_patches(V, F; eps_in = 2.0)
    end
    itf, _, _ = polyhedron_mesh(CurvedGeometry(patches), quads; nlev, n_quad = 12, tol = 1e-12, corner = :gcq)
    return itf
end

@testset "self_duffy_triangles: the triangle-wise contraction moves rows by rounding (cube nlev 2, octahedron nlev 1)" begin
    # every own node of every panel: the Duffy part against the point-by-point contraction above, relative to the self
    # row's Σ|row| (the walk's part is the same code in both)
    for (name, nlev) in ((:cube, 2), (:octahedron, 1))
        itf = pns_poly(name; nlev)
        ps = itf.panels
        worst = zeros(length(ps))
        @sync for ch in Iterators.partition(eachindex(ps), cld(length(ps), 2 * Threads.nthreads()))
            Threads.@spawn begin
                ws = DB._NearWS()                                                   # one task's workspace
                for p in ch
                    P = ps[p]; g = DB._near_geom(P); T = DB._self_targets(P); nt = length(T.ur)
                    ru, rv = P.ru, P.rv
                    Rrow = DB._self_rows!(zeros(size(ru.P, 2), nt, size(rv.P, 2)), g, ru, rv, T, ws)
                    Rn = zeros(size(Rrow)); Ro = zeros(size(Rrow))
                    for t in 1:nt
                        (k, l) = T.cell[t]
                        rect, G = DB._self_region(g, ru, rv, k, l, T.ur[t], T.vr[t])
                        DB._self_duffy!(Rn, g, ru, rv, t, T.ur[t], T.vr[t], k, l, rect, G, ws)
                        pns_duffy_points!(Ro, g, ru, rv, t, T.ur[t], T.vr[t], k, l, rect, G)
                        worst[p] = max(worst[p], maximum(abs, Rn[:, t, :] .- Ro[:, t, :]) / sum(abs, Rrow[:, t, :]))
                    end
                end
            end
        end
        flat = count(P -> DB._near_geom(P).c == (0.0, 0.0, 0.0), ps)
        @test maximum(worst) <= 1e-15
        @test name == :cube ? flat == length(ps) : flat < length(ps)                # both kernels' branches met
    end
end

pns_duffy_alloc(R, g, ru, rv, t, u0, v0, k, l, rect, G, ws, tu, tv) =
    @allocated DB._self_duffy!(R, g, ru, rv, t, u0, v0, k, l, rect, G, ws, tu, tv)

@testset "self_duffy_no_alloc: a warm Duffy contraction allocates nothing (given the near tables, as _self_rows! does)" begin
    gcq = DB.gcq_tensor_rule(edge_gcq_rule(11.9, 1.0; tol = 1e-12)); gl = DB.gl_tensor_rule(12)
    tju, tjv = pns_tj_rules()
    for (g, ru, rv) in ((pns_rect_geom(0.25, 0.5), gcq, gl), (pns_bilinear(), tju, tjv))
        T = pns_owned(ru, rv); t = cld(length(T.ur), 3)
        (k, l) = T.cell[t]
        rect, G = DB._self_region(g, ru, rv, k, l, T.ur[t], T.vr[t])
        R = zeros(size(ru.P, 2), length(T.ur), size(rv.P, 2)); ws = DB._NearWS()
        tu, tv = DB._tensor_near_tables(ru), DB._tensor_near_tables(rv)
        pns_duffy_alloc(R, g, ru, rv, t, T.ur[t], T.vr[t], k, l, rect, G, ws, tu, tv)
        @test pns_duffy_alloc(R, g, ru, rv, t, T.ur[t], T.vr[t], k, l, rect, G, ws, tu, tv) == 0
    end
end
