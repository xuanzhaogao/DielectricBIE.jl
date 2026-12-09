# Shared fixtures of the flat-panel near and self tests (planar_near_rows.jl, utils/gcq_fine_interpolation.jl): GCQ
# rules, bilinear flat panels with callable maps, and references for rows of a panel's parent interpolant that are
# independent of the package's geometry, near tables, traversal and duffy_rule. Included by each of those files
# (functions only, so including it twice is harmless).
using DielectricBIE
import DielectricBIE as DB
using LinearAlgebra

isdefined(@__MODULE__, :EP_RULES) ||
    (global EP_RULES = Dict{Tuple{Float64, Float64}, Tuple{DB.EdgeGCQRule, DB.TensorRule1D}}())
"The GCQ rule of the density powers [p] at tol, and its TensorRule1D (cached)."
ep_rule(p, tol) = get!(() -> (e = DB.edge_gcq_rule([p]; tol); (e, DB.gcq_tensor_rule(e))), EP_RULES, (p, tol))

"A flat panel y = anchor + u A + v B + u v C (A, B, C in a plane), rule ru in u and rv in v: a plain closure as its map."
function ep_panel(anchor, A, B, C, ru, rv)
    lmap = (u, v) -> Tuple(u .* A .+ v .* B .+ (u * v) .* C)
    return CurvedPanel(anchor, lmap, ru, rv; kind = :edge, dmap = (u, v) -> (Tuple(A .+ v .* C), Tuple(B .+ u .* C)))
end

# The references' own geometry of a flat panel (none of the package's): y(u, v) = o + u a + v b + u v c in the anchor
# frame from its map at the corners, and its diameter; pl_step(g, u, v, du, dv) = y(u + du, v + dv) - y(u, v) formed
# from the differences
function pl_geom(P)
    y(u, v) = DB.curved_lpoint(P, u, v)
    o = y(0.0, 0.0); a = y(1.0, 0.0) .- o; b = y(0.0, 1.0) .- o; c = y(1.0, 1.0) .- o .- a .- b
    cs = (o, o .+ a, o .+ b, y(1.0, 1.0))
    return (; o, a, b, c, diam = maximum(norm(collect(p .- r)) for p in cs, r in cs))
end
pl_step(g, u, v, du, dv) = du .* (g.a .+ (v + dv) .* g.c) .+ dv .* (g.b .+ u .* g.c)

# the single-layer node rule w_j / (4π |x_t - y_j|) of panel P at the targets T (3 × m), the coincident node skipped
# (what planar_slp_corrections subtracts, to add back to its rows)
function pl_slp_node_block(P, T::Matrix{Float64})
    B = zeros(size(T, 2), DB.num_points(P))
    for (j, y) in enumerate(P.points), t in axes(T, 2)
        r2 = (T[1, t] - y[1])^2 + (T[2, t] - y[2])^2 + (T[3, t] - y[3])^2
        r2 > 0 && (B[t, j] = P.weights[j] / (4π * sqrt(r2)))
    end
    return B
end

# a rule on the given fine segments: nz Gauss-Legendre nodes in each, the segments' own Lagrange bases (P the identity)
function pl_rule(segs; nz = 6)
    z0, wz = DB.gausslegendre(nz)
    x = reduce(vcat, [sa .+ (sb - sa) .* (1 .+ z0) ./ 2 for (sa, sb) in segs])
    w = reduce(vcat, [(sb - sa) / 2 .* wz for (sa, sb) in segs])
    return DB.TensorRule1D(x, w, segs, z0, wz, Matrix(1.0I, length(x), length(x)), 0.0)
end

# The reference integrals accumulate at the fine nodes of both directions (F; Fa the same of |kernel × basis|, whose
# 100 ε is the rounding floor of any quadrature of the row) and map to the basis by P at the end (pl_row).
pl_fine(P) = (zeros(size(P.ru.P, 1), size(P.rv.P, 1)), zeros(size(P.ru.P, 1), size(P.rv.P, 1)))
pl_row(P, F, Fa) = (vec(transpose(P.ru.P' * F * P.rv.P)), vec(transpose(abs.(P.ru.P)' * Fa * abs.(P.rv.P))))
pl_block(P, k, l) = ((k - 1) * length(P.ru.z0) .+ (1:length(P.ru.z0)), (l - 1) * length(P.rv.z0) .+ (1:length(P.rv.z0)))

# the Lagrange basis of fine segment k of rule r at the points x, times x^pw (nz × npoints)
pl_basis(r, k, x) = (sa = r.segs[k][1]; sb = r.segs[k][2];
                     DB._tensor_lagrange_mat(r.z0, r.bw, 2 .* (x .- sa) ./ (sb - sa) .- 1) .* (r.pw == 0 ? 1.0 : (x .^ r.pw)'))

# The boxes (k, ua, ub, l, va, vb) of fine pairs at the target x = y(ur, vr) + wt (normal nrm for Dᵀ, nothing for the
# single layer): each halved, the physically longer side, until it is c radii from the target, M-point Gauss-Legendre
# per direction (Gauss-Jacobi for the weight s^pw on a box touching s = 0). Points are offsets from the box's dyadic
# corner, so the parameter steps (ua - ur) + offset are exact relative to the box beside the target.
function pl_boxes!(F, Fa, P, g, ur, vr, wt, nrm, boxes; c = 6.0, M = 20)
    ru, rv = P.ru, P.rv
    gl = DB.gausslegendre(M)
    gj = (ru.pw == 0 ? gl : DB.gaussjacobi(M, 0.0, ru.pw), rv.pw == 0 ? gl : DB.gaussjacobi(M, 0.0, rv.pw))
    function dir(r, q, k, a, b)
        o, w = r.pw != 0 && a == 0 ? (b .* (1 .+ q[1]) ./ 2, (b / 2)^(r.pw + 1) .* q[2]) :
                                     ((b - a) .* (1 .+ gl[1]) ./ 2, (b - a) / 2 .* gl[2] .* (r.pw == 0 ? 1.0 : (a .+ (b - a) .* (1 .+ gl[1]) ./ 2) .^ r.pw))
        x = a .+ o
        sa, sb = r.segs[k]
        return x, o, w, DB._tensor_lagrange_mat(r.z0, r.bw, 2 .* (x .- sa) ./ (sb - sa) .- 1)
    end
    stack = [(b..., 0) for b in boxes]
    while !isempty(stack)
        k, ua, ub, l, va, vb, depth = pop!(stack)
        um = (ua + ub) / 2; vm = (va + vb) / 2
        rad = maximum(norm(pl_step(g, um, vm, s - um, s2 - vm)) for (s, s2) in ((ua, va), (ub, va), (ub, vb), (ua, vb)))
        if norm(wt .- pl_step(g, ur, vr, um - ur, vm - vr)) >= c * rad || depth >= 60
            xu, ou, wu, Lu = dir(ru, gj[1], k, ua, ub)
            xv, ov, wv, Lv = dir(rv, gj[2], l, va, vb)
            K = [begin
                     d = wt .- pl_step(g, ur, vr, (ua - ur) + ou[i], (va - vr) + ov[j])
                     J = norm(cross(collect(g.a .+ xv[j] .* g.c), collect(g.b .+ xu[i] .* g.c)))
                     wu[i] * wv[j] * J * (nrm === nothing ? 1 / (4π * norm(d)) : dot(nrm, d) / (4π * norm(d)^3))
                 end for i in eachindex(xu), j in eachindex(xv)]
            bu, bv = pl_block(P, k, l)
            F[bu, bv] .+= Lu * K * Lv'
            Fa[bu, bv] .+= abs.(Lu) * abs.(K) * abs.(Lv)'
        else
            lu = norm(pl_step(g, ua, vm, ub - ua, 0.0)); lv = norm(pl_step(g, um, va, 0.0, vb - va))
            us = lv > 2lu ? ((ua, ub),) : ((ua, um), (um, ub))
            vs = lu > 2lv ? ((va, vb),) : ((va, vm), (vm, vb))
            for (a1, b1) in us, (a2, b2) in vs
                push!(stack, (k, a1, b1, l, a2, b2, depth + 1))
            end
        end
    end
end

# The single layer at a point (u0, v0) of the panel itself over a rectangle Q = (ua, ub, va, vb) of the fine pair (k, l)
# holding it: a fan of 4 triangles from the target to Q's sides, each by Duffy's map y = x0 + ρ (p(t) - x0) (the 1/r
# singularity cancels against ρ; on a bilinear panel y - x0 = ρ [D_u (a + (v0 + ρ D_v) c) + D_v (b + u0 c)] exactly),
# M-point Gauss-Legendre in ρ, and in t along the side halved until a piece is `grade` × its distance from the target
# (in the panel's metric at the target), M-point Gauss-Legendre per piece. Independent of duffy_rule and its region.
function pl_singular!(F, Fa, P, g, u0, v0, k, l, Q; M = 20, grade = 0.25)
    ru, rv = P.ru, P.rv
    ua, ub, va, vb = Q
    tg, wg = DB.gausslegendre(M)
    yu0 = g.a .+ v0 .* g.c; yv0 = g.b .+ u0 .* g.c
    len(du, dv) = norm(du .* yu0 .+ dv .* yv0)
    U = Float64[]; V = Float64[]; W = Float64[]
    corners = ((ua, va), (ub, va), (ub, vb), (ua, vb))
    for s in 1:4
        p1, p2 = corners[s], corners[mod1(s + 1, 4)]
        d0 = (p1[1] - u0, p1[2] - v0); e = (p2[1] - p1[1], p2[2] - p1[2])
        det = abs(d0[1] * e[2] - d0[2] * e[1])
        det == 0 && continue
        # the closest point of the side piece [α, β] to the target, in the metric at the target
        G = (dot(yu0, yu0), dot(yu0, yv0), dot(yv0, yv0))
        ip(x, y) = x[1] * y[1] * G[1] + (x[1] * y[2] + x[2] * y[1]) * G[2] + x[2] * y[2] * G[3]
        tstar = -ip(d0, e) / ip(e, e)
        pieces = [(0.0, 1.0)]; done = Tuple{Float64, Float64}[]
        while !isempty(pieces)
            α, β = pop!(pieces)
            t = clamp(tstar, α, β)
            if len(e...) * (β - α) <= grade * len((d0 .+ t .* e)...) || β - α < 1e-30
                push!(done, (α, β))
            else
                push!(pieces, (α, (α + β) / 2), ((α + β) / 2, β))
            end
        end
        for (α, β) in done, j in 1:M
            t = α + (β - α) * (1 + tg[j]) / 2; wt = (β - α) / 2 * wg[j]
            D = d0 .+ t .* e
            for i in 1:M
                ρ = (1 + tg[i]) / 2; wρ = wg[i] / 2
                u = u0 + ρ * D[1]; v = v0 + ρ * D[2]
                sep = D[1] .* (g.a .+ (v0 + ρ * D[2]) .* g.c) .+ D[2] .* (g.b .+ u0 .* g.c)      # (y - x0) / ρ
                J = norm(cross(collect(g.a .+ v .* g.c), collect(g.b .+ u .* g.c)))
                push!(U, u); push!(V, v); push!(W, wρ * wt * det * J / (4π * norm(sep)))
            end
        end
    end
    Lu = pl_basis(ru, k, U); Lv = pl_basis(rv, l, V)
    bu, bv = pl_block(P, k, l)
    F[bu, bv] .+= Lu * Diagonal(W) * Lv'
    Fa[bu, bv] .+= abs.(Lu) * Diagonal(abs.(W)) * abs.(Lv)'
end

"The rows of P at the targets T (ur, vr, w, nrm as DB._NearTargets: x = y(ur, vr) + w, off the panel) by pl_boxes! over
every fine pair: (rows, |rows|)."
function ep_ref_rows(P, T; c = 6.0, M = 20, g = pl_geom(P))
    allb = [(k, sa, sb, l, ta, tb) for (k, (sa, sb)) in enumerate(P.ru.segs) for (l, (ta, tb)) in enumerate(P.rv.segs)]
    out = zeros(length(T.ur), size(P.ru.P, 2) * size(P.rv.P, 2)); mag = zero(out)
    for t in eachindex(T.ur)
        F, Fa = pl_fine(P)
        pl_boxes!(F, Fa, P, g, T.ur[t], T.vr[t], T.w[:, t], T.nrm === nothing ? nothing : T.nrm[:, t], allb; c, M)
        out[t, :], mag[t, :] = pl_row(P, F, Fa)
    end
    return out, mag
end

"""
The single-layer self row of P at its point (u0, v0) in the fine pair (k, l): every other fine pair by pl_boxes!, the
pair (k, l) itself by pl_singular!. Returns (row, |row|) in the node basis. `g` (fields o, a, b, c) the panel's
geometry, by default the references' own (pl_geom); ep_ref_rows takes it too, for targets placed in another one.
"""
function sp_self_ref(P, u0, v0, k, l; c = 6.0, M = 20, grade = 0.25, g = pl_geom(P))
    F, Fa = pl_fine(P)
    other = [(k2, sa, sb, l2, ta, tb) for (k2, (sa, sb)) in enumerate(P.ru.segs) for (l2, (ta, tb)) in enumerate(P.rv.segs)
             if (k2, l2) != (k, l)]
    pl_boxes!(F, Fa, P, g, u0, v0, zeros(3), nothing, other; c, M)
    pl_singular!(F, Fa, P, g, u0, v0, k, l, (P.ru.segs[k]..., P.rv.segs[l]...); M, grade)
    return pl_row(P, F, Fa)
end
