# Test-only references for near rows, independent of the near traversal of src/kernel/near_walk.jl [R2-5, R3-5]:
# - _near_row_ref(kern, p, xl; η, maxdepth, M): the fine-grid product integration of tensor_near_row (a copy of
#   _tensor_near_row_fine at 2e740d4) with the leaf order M as a parameter. Every (fine u-segment, fine v-segment) pair of
#   the TensorPanel p on its own, its quadtree halved until each leaf is η × its size from the target; leaves by M-point
#   Gauss-Legendre (Gauss-Jacobi for the weight s^pw on a leaf touching the edge) with the segments' Lagrange bases, or
#   by a far whole segment's own nodes when it has M or more. Two changes to the copy, without which it does not
#   converge in M on rows of GCQ rules (12 vs 24 points: 4e-14 for pw = -0.6, 2.7e-12 for pw = -0.9 at tol 1e-10):
#   (1) a leaf is halved in coordinates x relative to its segment's start s_a and its points are offsets δ from its
#   lower bound x_a (the kernel sees ((s_a - c) + x_a) + δ, the basis x_a + δ): the copy's offsets from the target's
#   projection c put the points of the segment [0, 5.7e-14] at the ulp of c = 0.4, 1e-3 of the segment, and single
#   fine rows erred by ~1e-4 (sums against the smooth factor 1 did not);
#   (2) the weighted segment at the edge (s^pw, pw ≠ 0) never by its own nodes, whose weights are interpolatory (exact
#   for s^pw × degree nz - 1 only), but by M-point Gauss-Jacobi leaves (the whole weighted edge segment never by its
#   node weights), the Gauss-Jacobi rules refined in BigFloat (FastGaussQuadrature's are off by ~1e-13 for
#   pw = -0.9). _near_row_ref_fine returns the rows at the fine nodes (the smooth factor's Lagrange bases, s^pw in
#   the weights), _near_row_ref their projection by the rules' P; _near_row_abs_ref the same quadrature of |K φ_j|
#   (A_j = ∫ |K φ_j|, the scale of the floors in the Global Constraints' metrics), and a method of it for a flat
#   bilinear panel given by its affine coefficients (its own quadtree on every pair of fine segments, the same leaf
#   rules: the scale of the reuse tests' rows on polyhedron panels). The leaves' distances and the
#   segments' Lagrange bases are the reference's own (_near_ref_dist; _near_ref_bw and _near_ref_lagrange!, the
#   barycentric weights from the nodes alone), never the package's (_tensor_leaf_dist, the rules' bw, _barycentric!):
#   it outlives the old engine, and an error in the package's barycentric path shows in a comparison against it
#   (near_reference_independent);
# - rect_sl_big(x, A, B, σ) / rect_dt_big(x, A, B, σ): the single layer S[σ] of the rectangle [0, A] × [0, B] of the
#   plane ζ = 0 at x = (ξ, η, ζ), ζ ≠ 0, and its gradient ∇_x S[σ] (Dᵀ with the target normal n is n·∇S), for the
#   densities σ = :one, :u (= ξ'/A) and :v (= η'/B), closed forms in BigFloat;
# - weighted_sl_big(x, A, B, p; q): S of the density u^p v^q (q = 0, 1; u = ξ'/A, v = η'/B) on the same rectangle,
#   the v integral in closed form and the u integral by HCubature's hquadrature in BigFloat in the variable
#   s = u^(p+1) (u^p du = ds / (p + 1)), where the density's singularity at the edge u = 0 is gone; for a target on the
#   rectangle (ζ = 0) split at its s, where the v integral has a logarithmic singularity;
# - pnw_q, pnw_terms, pnw_nterms, pnw_rect, pnw_tiles: exact checks of the near traversal's leaves (rational arithmetic
#   on the boxes' bounds), shared by the walk and self-row tests.
# Functions only: including the file twice is harmless.
using DielectricBIE
import DielectricBIE as DB
using LinearAlgebra
using HCubature

isdefined(@__MODULE__, :NEAR_REF_RULES) ||
    (global NEAR_REF_RULES = Dict{Tuple{Int, Float64}, Tuple{Vector{Float64}, Vector{Float64}}}())
# M-point Gauss-Jacobi for the weight (1 + x)^pw on [-1, 1] (Gauss-Legendre for pw = 0), cached
_near_ref_gq(M, pw) = get!(() -> pw == 0 ? DB.gausslegendre(M) : _near_ref_gj(M, Float64(pw)), NEAR_REF_RULES, (M, Float64(pw)))

# P_n^(α, β)(x) by the three-term recurrence
function _near_ref_jacobi(n, α, β, x)
    n == 0 && return one(x)
    p0, p1 = one(x), (α - β) / 2 + (α + β + 2) * x / 2
    for k in 2:n
        s = 2k + α + β
        p0, p1 = p1, ((s - 1) * (s * (s - 2) * x + α^2 - β^2) * p1 - 2 * (k + α - 1) * (k + β - 1) * s * p0) /
                     (2k * (k + α + β) * (s - 2))
    end
    return p1
end
# FastGaussQuadrature's Gauss-Jacobi is off by up to ~5e-13 (nodes, relative to 1 + x) and ~2e-13 (weights) for
# pw = -0.9 at 24 to 64 points: its nodes refined by Newton's method on P_M^(0, pw) in BigFloat, with the derivative
# (M + pw + 1)/2 P_{M-1}^(1, pw + 1), and the weights ∝ 1 / ((1 - x²) P'(x)²) scaled to ∫ (1 + x)^pw = 2^(pw+1)/(pw+1)
function _near_ref_gj(M, pw)
    setprecision(BigFloat, 160) do
        β = big(pw)
        dP(x) = (M + β + 1) / 2 * _near_ref_jacobi(M - 1, big(1), β + 1, x)
        x = big.(DB.gaussjacobi(M, 0.0, pw)[1])
        for _ in 1:6
            x .-= _near_ref_jacobi.(M, big(0), β, x) ./ dP.(x)
        end
        w = 1 ./ ((1 .- x .^ 2) .* dP.(x) .^ 2)
        w .*= (2^(β + 1) / (β + 1)) / sum(w)
        return Float64.(x), Float64.(w)
    end
end

# whether segment k of r is the weighted one at the edge, which its own nodes integrate only as an interpolant
_near_ref_weighted(r, k) = r.pw != 0 && r.segs[k][1] == 0

# The reference's own Lagrange basis of the nodes z (a segment's, on [-1, 1]): the barycentric weights from the products
# of the nodes' differences in BigFloat (scaled to max 1), and the second (true) barycentric form at τ (nz × points,
# into L), the exact node a unit vector. Independent of the package's rule data (bw) and code.
function _near_ref_bw(z)
    bz = big.(z)
    b = [1 / prod(bz[i] - bz[m] for m in eachindex(z) if m != i) for i in eachindex(z)]
    return Float64.(b ./ maximum(abs, b))
end
function _near_ref_lagrange!(L, z, bw, τ)
    for (a, x) in enumerate(τ)
        j = findfirst(==(x), z)
        if j !== nothing
            L[:, a] .= 0.0; L[j, a] = 1.0
            continue
        end
        s = 0.0
        for i in eachindex(z)
            L[i, a] = bw[i] / (x - z[i]); s += L[i, a]
        end
        for i in eachindex(z)
            L[i, a] /= s
        end
    end
    return L
end
_near_ref_lagrange(z, bw, τ) = _near_ref_lagrange!(zeros(length(z), length(τ)), z, bw, τ)

# the distance from the target to the leaf [ua, ub] × [va, vb] of the rectangle panel p: (tu, tv) the target's offsets
# and the leaf's bounds from the target's projection (clamped to the panel), h its height above the plane
_near_ref_dist(p, tu, tv, h, ua, ub, va, vb) =
    sqrt(((tu - clamp(tu, ua, ub)) * p.Lu)^2 + ((tv - clamp(tv, va, vb)) * p.Lv)^2 + h^2)

# _tensor_leaf_rule with M points on the leaf [s_a + xa, s_a + xb] ⊂ segment k = [s_a, s_b]: its points as offsets δ
# from s_a + xa (exact relative to the leaf wherever it lies), the weights (with s^pw and the length L) and the segment's
# Lagrange basis at the points (nothing for the segment's own nodes; bw the reference's weights of r.z0)
function _near_leaf_rule_ref(r, bw, L, k, xa, xb, M)
    sa, sb = r.segs[k]; ws = sb - sa
    if xa == 0 && xb == ws && length(r.z0) >= M && !_near_ref_weighted(r, k)
        return r.fx[:, k] .- sa, L .* r.fw[:, k], nothing
    elseif _near_ref_weighted(r, k) && xa == 0
        zj, wj = _near_ref_gq(M, r.pw)
        δ = xb .* (1 .+ zj) ./ 2
        wts = (xb / 2)^(r.pw + 1) .* wj .* L
    else
        zm, wm = _near_ref_gq(M, 0.0)
        δ = (xb - xa) .* (1 .+ zm) ./ 2
        wts = (xb - xa) / 2 .* wm .* L .* (r.pw == 0 ? 1.0 : (sa .+ (xa .+ δ)) .^ r.pw)
    end
    return δ, wts, _near_ref_lagrange(r.z0, bw, 2 .* (xa .+ δ) ./ ws .- 1)
end

"""
The rows of the TensorPanel p at the target xl (p's anchor frame) at the fine nodes: (nsegs_u nz_u) × (nsegs_v nz_v).
With `absolute`, ∫ |K φ_j| in the node basis instead (nb_u × nb_v): each leaf's basis at its points projected by P first.
"""
function _near_row_ref_fine(kern::F, p::TensorPanel, xl; η = 6.0, maxdepth = 120, M = 12, absolute::Bool = false) where F
    ru, rv = p.ru, p.rv
    nzu, nzv = length(ru.z0), length(rv.z0)
    bwu, bwv = _near_ref_bw(ru.z0), _near_ref_bw(rv.z0)
    rowfine = absolute ? zeros(size(ru.P, 2), size(rv.P, 2)) : zeros(length(ru.segs) * nzu, length(rv.segs) * nzv)
    # |the basis| at a leaf's points (nb × points), from the segment's Lagrange basis there (nothing: its own nodes)
    absbasis(r, i, B) = abs.(B === nothing ? r.P[i, :]' : r.P[i, :]' * B)
    direct = nzu >= M && nzv >= M
    r0 = xl .- p.o
    ut = dot(r0, p.eu) / p.Lu; vt = dot(r0, p.ev) / p.Lv; h = dot(r0, p.normal)
    cu = clamp(ut, 0.0, 1.0); cv = clamp(vt, 0.0, 1.0)
    tu = ut - cu; tv = vt - cv
    sep(ou, ov) = ((tu - ou) * p.Lu) .* p.eu .+ ((tv - ov) * p.Lv) .* p.ev .+ h .* p.normal
    stack = NTuple{5, Float64}[]
    for (ku, (sau, sbu)) in enumerate(ru.segs), (kv, (sav, sbv)) in enumerate(rv.segs)
        iu = (ku - 1) * nzu .+ (1:nzu); iv = (kv - 1) * nzv .+ (1:nzv)
        cu0, cv0 = sau - cu, sav - cv                     # the segments' starts as offsets from the target's projection
        if direct && !_near_ref_weighted(ru, ku) && !_near_ref_weighted(rv, kv) &&
           _near_ref_dist(p, tu, tv, h, cu0, sbu - cu, cv0, sbv - cv) > η * max((sbu - sau) * p.Lu, (sbv - sav) * p.Lv)
            if absolute
                K = [kern(sep(ru.fx[a, ku] - cu, rv.fx[b, kv] - cv)) * (p.Lu * ru.fw[a, ku]) * (p.Lv * rv.fw[b, kv])
                     for a in 1:nzu, b in 1:nzv]
                rowfine .+= absbasis(ru, iu, nothing) * abs.(K) * absbasis(rv, iv, nothing)'
                continue
            end
            @inbounds for b in 1:nzv, a in 1:nzu
                rowfine[iu[a], iv[b]] += kern(sep(ru.fx[a, ku] - cu, rv.fx[b, kv] - cv)) *
                                         (p.Lu * ru.fw[a, ku]) * (p.Lv * rv.fw[b, kv])
            end
            continue
        end
        empty!(stack); push!(stack, (0.0, sbu - sau, 0.0, sbv - sav, 0.0))
        while !isempty(stack)
            ua, ub, va, vb, depth = pop!(stack)
            du = (ub - ua) * p.Lu; dv = (vb - va) * p.Lv
            d = _near_ref_dist(p, tu, tv, h, cu0 + ua, cu0 + ub, cv0 + va, cv0 + vb)
            if d <= η * max(du, dv) && depth < maxdepth
                su = du > dv / 2 && η * du >= d
                sv = dv > du / 2 && η * dv >= d
                !su && !sv && (du >= dv ? (su = true) : (sv = true))
                us = su ? ((ua, (ua + ub) / 2), ((ua + ub) / 2, ub)) : ((ua, ub),)
                vs = sv ? ((va, (va + vb) / 2), ((va + vb) / 2, vb)) : ((va, vb),)
                for (a1, b1) in us, (a2, b2) in vs
                    push!(stack, (a1, b1, a2, b2, depth + 1))
                end
                continue
            end
            pu, wu, Bu = _near_leaf_rule_ref(ru, bwu, p.Lu, ku, ua, ub, M)
            pv, wv, Bv = _near_leaf_rule_ref(rv, bwv, p.Lv, kv, va, vb, M)
            K = [kern(sep((cu0 + ua) + pu[a], (cv0 + va) + pv[b])) * wu[a] * wv[b] for a in eachindex(pu), b in eachindex(pv)]
            if absolute
                rowfine .+= absbasis(ru, iu, Bu) * abs.(K) * absbasis(rv, iv, Bv)'
                continue
            end
            C = Bu === nothing ? K : Bu * K
            C = Bv === nothing ? C : C * Bv'
            @views rowfine[iu, iv] .+= C
        end
    end
    return rowfine
end

"The row of p at xl in its node basis (node (i_u, j_v) at (i_u - 1) n_v + j_v), as tensor_near_row orders it."
_near_row_ref(kern::F, p::TensorPanel, xl; kw...) where F =
    vec(permutedims(p.ru.P' * _near_row_ref_fine(kern, p, xl; kw...) * p.rv.P))

"A_j = ∫_p |K φ_j| (the order of _near_row_ref), on _near_row_ref's quadrature."
_near_row_abs_ref(kern::F, p::TensorPanel, xl; kw...) where F =
    vec(permutedims(_near_row_ref_fine(kern, p, xl; absolute = true, kw...)))

"""
    _near_row_abs_ref(kern, (o, a, b, c), ru, rv, x; η = 4, M = 12, maxdepth = 60)

A_j = ∫ |K φ_j| (the order of _near_row_ref) on the flat bilinear panel y(u, v) = o + u a + v b + u v c (a polyhedron
panel's affine coefficients, tuples) with rules ru, rv, at x (the same frame), K = kern(x - y) |y_u × y_v|: every pair of
fine segments on its own, its quadtree split until a leaf's centre is (1 + η) circumradii from x (in the direction
physically longer than half the other, both otherwise), leaves by _near_leaf_rule_ref (M points, Gauss-Jacobi on the
weighted edge segment's leaves from 0, the reference's Lagrange bases). The scale of rows on bilinear panels (the reuse
tests'), where the rectangle's reference does not apply; it shares nothing with the package's walk, maps or kernels.
"""
function _near_row_abs_ref(kern::F, (o, a, b, c), ru, rv, x; η = 4.0, M = 12, maxdepth = 60) where F
    nzu, nzv = length(ru.z0), length(rv.z0)
    bwu, bwv = _near_ref_bw(ru.z0), _near_ref_bw(rv.z0)
    A = zeros(size(ru.P, 2), size(rv.P, 2))
    y(u, v) = o .+ u .* a .+ v .* b .+ (u * v) .* c
    jac(u, v) = norm(cross(collect(a .+ v .* c), collect(b .+ u .* c)))
    absbasis(r, i, B) = abs.(B === nothing ? r.P[i, :]' : r.P[i, :]' * B)
    stack = NTuple{5, Float64}[]
    for (ku, (sau, sbu)) in enumerate(ru.segs), (kv, (sav, sbv)) in enumerate(rv.segs)
        iu = (ku - 1) * nzu .+ (1:nzu); iv = (kv - 1) * nzv .+ (1:nzv)
        empty!(stack); push!(stack, (0.0, sbu - sau, 0.0, sbv - sav, 0.0))
        while !isempty(stack)
            ua, ub, va, vb, depth = pop!(stack)
            uc = sau + (ua + ub) / 2; vc = sav + (va + vb) / 2; yc = y(uc, vc)
            rad = maximum(norm(y(sau + s, sav + t) .- yc) for s in (ua, ub), t in (va, vb))
            if norm(x .- yc) <= (1 + η) * rad && depth < maxdepth
                lu = norm(a .+ vc .* c) * (ub - ua); lv = norm(b .+ uc .* c) * (vb - va)
                um = (ua + ub) / 2; vm = (va + vb) / 2
                us = lu > lv / 2 ? ((ua, um), (um, ub)) : ((ua, ub),)
                vs = lv > lu / 2 ? ((va, vm), (vm, vb)) : ((va, vb),)
                for (a1, b1) in us, (a2, b2) in vs
                    push!(stack, (a1, b1, a2, b2, depth + 1))
                end
                continue
            end
            pu, wu, Bu = _near_leaf_rule_ref(ru, bwu, 1.0, ku, ua, ub, M)
            pv, wv, Bv = _near_leaf_rule_ref(rv, bwv, 1.0, kv, va, vb, M)
            K = [(u = (sau + ua) + pu[i]; v = (sav + va) + pv[j]; abs(kern(x .- y(u, v))) * jac(u, v) * wu[i] * wv[j])
                 for i in eachindex(pu), j in eachindex(pv)]
            A .+= absbasis(ru, iu, Bu) * K * absbasis(rv, iv, Bv)'
        end
    end
    return vec(permutedims(A))
end

# ---- closed forms of the rectangle [0, A] × [0, B] (plane ζ = 0) at (ξ, η, ζ), in BigFloat ----
# [[f]]: f(X, Y) at the corners X = ξ' - ξ, Y = η' - η of the rectangle, with the signs of a double integral
_rect_cs(f, ξ, η, A, B) = f(A - ξ, B - η) - f(-ξ, B - η) - f(A - ξ, -η) + f(-ξ, -η)
_ash(Y, ρ) = iszero(Y) ? zero(Y) : asinh(Y / ρ)
_xash(X, Y, ρ) = iszero(X) ? zero(X) : X * _ash(Y, ρ)

# (1/4π) ∫∫ σ / R and its gradient in x, by the corner sums of the antiderivatives (ζ ≠ 0):
# F = X asinh(Y/ρ_X) + Y asinh(X/ρ_Y) - ζ atan(XY/(ζR)) of 1/R, G = (Y R + ρ_X² asinh(Y/ρ_X))/2 of X/R, Gv the same
# with X, Y exchanged (ρ_X² = X² + ζ², ρ_Y² = Y² + ζ²); ∂F/∂X ≡ asinh(Y/ρ_X), ∂F/∂Y ≡ asinh(X/ρ_Y),
# ∂F/∂ζ ≡ -atan(XY/(ζR)), ∂G/∂X ≡ X asinh(Y/ρ_X), ∂G/∂Y = R, ∂G/∂ζ = ζ asinh(Y/ρ_X) (≡: up to terms in one variable,
# which the corner sum cancels), and X = ξ' - ξ, so ∂/∂ξ = -∂/∂X.
function _rect_parts(x, A, B)
    ξ, η, ζ = big.(x); A = big(A); B = big(B)
    iszero(ζ) && throw(ArgumentError("rect_*_big: the target must lie off the rectangle's plane"))
    R(X, Y) = sqrt(X^2 + Y^2 + ζ^2)
    ρx(X) = sqrt(X^2 + ζ^2); ρy(Y) = sqrt(Y^2 + ζ^2)
    cs(f) = _rect_cs(f, ξ, η, A, B)
    F = cs((X, Y) -> _xash(X, Y, ρx(X)) + _xash(Y, X, ρy(Y)) - ζ * atan(X * Y / (ζ * R(X, Y))))
    G = cs((X, Y) -> (Y * R(X, Y) + ρx(X)^2 * _ash(Y, ρx(X))) / 2)
    Gv = cs((X, Y) -> (X * R(X, Y) + ρy(Y)^2 * _ash(X, ρy(Y))) / 2)
    Ax = cs((X, Y) -> _ash(Y, ρx(X)))                  # ∂F/∂X
    Ay = cs((X, Y) -> _ash(X, ρy(Y)))                  # ∂F/∂Y
    At = cs((X, Y) -> atan(X * Y / (ζ * R(X, Y))))     # -∂F/∂ζ
    XAx = cs((X, Y) -> _xash(X, Y, ρx(X)))             # ∂G/∂X
    YAy = cs((X, Y) -> _xash(Y, X, ρy(Y)))             # ∂Gv/∂Y
    Rc = cs(R)                                          # ∂G/∂Y = ∂Gv/∂X
    return (; ξ, η, ζ, A, B, F, G, Gv, Ax, Ay, At, XAx, YAy, Rc)
end

"S[σ] = ∫∫ σ / (4π |x - y|) over the rectangle [0, A] × [0, B] at x = (ξ, η, ζ), ζ ≠ 0; σ = :one, :u or :v (BigFloat)."
function rect_sl_big(x, A, B, σ::Symbol = :one)
    setprecision(BigFloat, 256) do
        c = _rect_parts(x, A, B)
        σ == :one && return c.F / (4 * big(π))
        σ == :u && return (c.G + c.ξ * c.F) / (4 * big(π) * c.A)
        σ == :v && return (c.Gv + c.η * c.F) / (4 * big(π) * c.B)
        throw(ArgumentError("σ must be :one, :u or :v"))
    end
end

"∇_x S[σ] at x = (ξ, η, ζ) (components along ξ, η, ζ), as rect_sl_big; Dᵀ with the target normal n is n·∇S (BigFloat)."
function rect_dt_big(x, A, B, σ::Symbol = :one)
    setprecision(BigFloat, 256) do
        c = _rect_parts(x, A, B); f = 4 * big(π)
        g1 = (-c.Ax, -c.Ay, -c.At)                     # ∇ of [[F]]
        σ == :one && return g1 ./ f
        if σ == :u                                      # ([[G]] + ξ [[F]]) / A
            return (c.F - c.XAx + c.ξ * g1[1], -c.Rc + c.ξ * g1[2], c.ζ * c.Ax + c.ξ * g1[3]) ./ (f * c.A)
        elseif σ == :v                                  # ([[Gv]] + η [[F]]) / B
            return (-c.Rc + c.η * g1[1], c.F - c.YAy + c.η * g1[2], c.ζ * c.Ay + c.η * g1[3]) ./ (f * c.B)
        end
        throw(ArgumentError("σ must be :one, :u or :v"))
    end
end

"""
    weighted_sl_big(x, A, B, p; q = 0, rtol = 1e-24) -> BigFloat

∫∫ u^p v^q / (4π |x - y|) over the rectangle [0, A] × [0, B] (u = ξ'/A, v = η'/B, dA = A B du dv) at x = (ξ, η, ζ)
(q = 0 or 1): the v integral in closed form, the u integral by `hquadrature` in BigFloat in s = u^(p+1). A target on the
rectangle (ζ = 0, 0 < ξ < A: the single layer's weak singularity) splits the u integral at its own s, where the v
integral is logarithmic in |ξ' - ξ|; the adaptive rule converges toward that endpoint.
"""
function weighted_sl_big(x, A, B, p; q::Int = 0, rtol = 1e-24)
    q in (0, 1) || throw(ArgumentError("q must be 0 or 1"))
    setprecision(BigFloat, 192) do
        ξ, η, ζ = big.(x); A = big(A); B = big(B); p = big(p)
        # ∫_0^1 v^q B / sqrt(X² + ζ² + (vB - η)²) dv
        function J(X)
            ρ = sqrt(X^2 + ζ^2)
            a = asinh((B - η) / ρ) + asinh(η / ρ)
            q == 0 && return a
            return (sqrt(ρ^2 + (B - η)^2) - sqrt(ρ^2 + η^2) + η * a) / B
        end
        f(s) = J(s^(1 / (p + 1)) * A - ξ)
        cuts = iszero(ζ) && 0 < ξ < A ? [big(0.0), (ξ / A)^(p + 1), big(1.0)] : [big(0.0), big(1.0)]
        I = sum(hquadrature(f, cuts[i], cuts[i + 1]; rtol, atol = 0, maxevals = 10^6)[1] for i in 1:length(cuts) - 1)
        return A * I / ((p + 1) * 4 * big(π))
    end
end

# ---- exact checks of the near traversal's leaves ----
# exact values: a Float64, an origin (the sum of its terms), a box's bounds (u lower, u upper, v lower, v upper)
pnw_q(x::Float64) = Rational{BigInt}(x)
pnw_terms(o::DB._Origin) = [getfield(o, f) for f in fieldnames(DB._Origin)]
pnw_q(o::DB._Origin) = sum(pnw_q, pnw_terms(o))
pnw_nterms(o::DB._Origin) = count(!=(0), pnw_terms(o))
pnw_rect(b::DB._NearBox) = (pnw_q(b.ou) + pnw_q(b.ua), pnw_q(b.ou) + pnw_q(b.ub), pnw_q(b.ov) + pnw_q(b.va), pnw_q(b.ov) + pnw_q(b.vb))

# Whether the boxes tile the rectangle `dom` minus the rectangle e (NaNs: none) exactly: every box of positive widths
# inside dom and apart from e, no two overlapping, their areas summing to dom's minus e's (e ⊂ dom)
function pnw_tiles(boxes, e; dom = (0.0, 1.0, 0.0, 1.0))
    R = [pnw_rect(b) for b in boxes]
    D = pnw_q.(dom)
    all(r -> r[1] < r[2] && r[3] < r[4] && r[1] >= D[1] && r[2] <= D[2] && r[3] >= D[3] && r[4] <= D[4], R) || return false
    ex = 0 // 1
    if !isnan(e[1])
        E = pnw_q.(e)
        all(r -> r[2] <= E[1] || r[1] >= E[2] || r[4] <= E[3] || r[3] >= E[4], R) || return false
        ex = (E[2] - E[1]) * (E[4] - E[3])
    end
    sum(r -> (r[2] - r[1]) * (r[4] - r[3]), R) == (D[2] - D[1]) * (D[4] - D[3]) - ex || return false
    # no two overlapping: a sweep by the lower u bound, outward-rounded Float64 bounds as a filter, then exact
    F = [(prevfloat(Float64(r[1])), nextfloat(Float64(r[2])), prevfloat(Float64(r[3])), nextfloat(Float64(r[4]))) for r in R]
    p = sortperm(F; by = first)
    for (ii, i) in enumerate(p), j in view(p, ii + 1:length(p))
        F[j][1] >= F[i][2] && break
        (F[j][3] >= F[i][4] || F[j][4] <= F[i][3]) && continue
        a, b = R[i], R[j]
        a[2] <= b[1] || b[2] <= a[1] || a[4] <= b[3] || b[4] <= a[3] || return false
    end
    return true
end
