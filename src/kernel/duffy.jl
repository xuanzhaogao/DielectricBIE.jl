# The sinh-mapped polar (Duffy) rule: quadrature of f = g / r on a rectangle of a panel's parameter square, with g smooth
# and r the distance to a target point c of the rectangle (the integrable 1/r of a target on its own curved panel).
# The rectangle is cut into the four triangles from c to its sides. In a triangle, the polar substitution
# z = c + ρ (side point) turns 1/r into a smooth integrand in ρ, but along the side the integrand still has a peak of
# width s (the distance of c from the side line) when c is close to the side: the sinh map t = t* + s sinh(τ) around the
# foot t* of c on the side resolves it with `nside` Gauss-Legendre points in τ. s comes from the Lagrange identity
# (no cancellation), so the rule stays accurate to rounding for targets arbitrarily close to a side (measured to 1e-15
# in a unit square) and fails only for a G that is not positive definite.
#
# A side close to the target (s < DUFFY_NEAR in units of its length, its foot strictly inside) gets 2 nside points: the
# sinh map spends its points on the peak, and with nside = 32 too few were left for a smooth g that varies along the
# rest of a long side. On a curved GCQ panel's last fine segment (u ∈ [0.5, 1]) with the target 1e-3 … 1e-7 from a
# v-end, 32 points left 1e-11 … 7e-8 of max|row| (g carries the segment's degree-13 basis), 64 points ≤ 4e-15; split at
# the foot into two maps of 32 points each, 6e-11. Unrefined sides at s ≥ 0.06 measured ≤ 3e-15, at s = 0.02 up to
# 4e-13.

const DUFFY_NRHO = 16      # points in ρ, along each ray from the target to a side
const DUFFY_NSIDE = 32     # points along each side, in the sinh-mapped variable
const DUFFY_NEAR = 0.1     # a side closer than this (× its length) to the target, its foot inside: 2 DUFFY_NSIDE points

# Gauss-Legendre on [0, 1]; the sizes in use are tabulated (a read-only Dict, safe from threads)
_gl01(n) = ((t, w) = gausslegendre(n); ((1 .+ t) ./ 2, w ./ 2))
# (the self rows' nρ, _self_nrho, is even and from 16: up to 26 while nz_u + nz_v ≤ 43, larger rules beyond it, up to
# 64 in the table and computed on demand past it)
const _DUFFY_GL = Dict(n => _gl01(n) for n in (DUFFY_NRHO:2:64..., 2DUFFY_NSIDE))
_duffy_gl(n) = get(() -> _gl01(n), _DUFFY_GL, n)

# the map of the side p0 + t e, t ∈ [0, 1] (p0 relative to the target, e the side vector, det = |p0 × e| > 0), in the
# metric G = (E, F, Gg): t = t* + s sinh(a + (b - a) τ), τ ∈ [0, 1], with t* the foot of the target on the side line and
# s its distance from it, both in G (in units of the side parameter t); the weights carry the Jacobian of the
# substitution, (b - a) s cosh(a + (b - a) τ). With A = |e|²_G, B = ⟨p0, e⟩_G and C = |p0|²_G, s² = (C - B²/A)/A, which
# is (E Gg - F²) det² / A² by the Lagrange identity: the subtraction C - B²/A loses all digits as s → 0 (it threw for
# s ≲ 3e-9), the product does not. Returns (t*, s, a, b, near), `near` for a side close to the target (s < DUFFY_NEAR,
# 0 < t* < 1: 2 nside points)
function _duffy_side(p0, e, G, det)
    E, F, Gg = G
    A = E * e[1]^2 + 2F * e[1] * e[2] + Gg * e[2]^2
    B = E * p0[1] * e[1] + F * (p0[1] * e[2] + p0[2] * e[1]) + Gg * p0[2] * e[2]
    tstar = -B / A
    s = sqrt(E * Gg - F^2) * det / A
    return tstar, s, asinh(-tstar / s), asinh((1 - tstar) / s), s < DUFFY_NEAR && 0 < tstar < 1
end

# The pieces of the rule, shared by duffy_rule (its points listed) and the self rows' triangle-wise contraction
# (near_self.jl, which forms the same points and weights without listing them): the check of G, triangle i of the
# rectangle around c (its side, the side's map and rule), a side point, and the points of the ray through it.

# G = (E, F, Gg) positive definite, else an ArgumentError
@inline _duffy_check(G) = (G[1] > 0 && G[1] * G[3] > G[2]^2) ||
    throw(ArgumentError("duffy_rule: the first fundamental form G must be positive definite"))

# Triangle i (1 … 4) of the rectangle rect = (ua, ub, va, vb) around c: from c to the side from corner i to corner i + 1
# of (ua, va), (ub, va), (ub, vb), (ua, vb) (sides along u, v, u, v), as (p0, e, det, map, (τ, wτ)): p0 the side's first
# corner from c, e the side, det = |p0 × e| (twice the triangle's area, the Jacobian of (ρ, t) ↦ c + ρ (p0 + t e); 0 for
# a side through c, which has no triangle), map _duffy_side's, and the side's Gauss-Legendre rule on [0, 1] (2 nside
# points along a side near c)
@inline function _duffy_triangle(c, rect, G, i::Int, nside::Int)
    ua, ub, va, vb = rect
    corners = ((ua, va), (ub, va), (ub, vb), (ua, vb))
    p = corners[i]; q = corners[mod1(i + 1, 4)]
    p0 = (p[1] - c[1], p[2] - c[2]); e = (q[1] - p[1], q[2] - p[2])
    det = abs(p0[1] * e[2] - p0[2] * e[1])
    det == 0 && return p0, e, det, (0.0, 0.0, 0.0, 0.0, false), _duffy_gl(nside)
    map = _duffy_side(p0, e, G, det)
    return p0, e, det, map, _duffy_gl(map[5] ? 2nside : nside)
end

# the side point of the rule's node τj (weight wτj) on the side p0 + t e with the map (t*, s, a, b): its offset from c
# (dzu, dzv) and weight wj, t = t* + s sinh(x), x = a + (b - a) τj
@inline function _duffy_side_point(p0, e, map, τj::Float64, wτj::Float64)
    tstar, s, a, b, _ = map
    x = a + (b - a) * τj
    tj = tstar + s * sinh(x); wj = wτj * (b - a) * s * cosh(x)
    return p0[1] + tj * e[1], p0[2] + tj * e[2], wj
end

# the point ρk (weight wρk) of the ray from c through the side point (dzu, dzv) of weight wj, in the triangle of det:
# its offset from c and weight (the polar substitution's Jacobian ρ det included)
@inline _duffy_ray_point(dzu::Float64, dzv::Float64, wj::Float64, det::Float64, ρk::Float64, wρk::Float64) =
    (ρk * dzu, ρk * dzv, wρk * wj * ρk * det)

"""
    duffy_rule(c, rect, G; nρ = DUFFY_NRHO, nside = DUFFY_NSIDE) -> (du, dv, w)

Quadrature on the parameter rectangle `rect = (ua, ub, va, vb)` for integrands `g(u, v) / r`, with `g` smooth and `r` the
distance to the target `c = (u0, v0)` in the first fundamental form `G = (E, F, Gg)` at `c`. The nodes are the offsets
`(du, dv)` from `c`, so `Σ w[q] f(u0 + du[q], v0 + dv[q]) ≈ ∫_rect f du dv` (the parameter measure, the Jacobian of the
polar substitution included in `w`). `c` lies in `rect`; a side through `c` contributes nothing (its triangle is
degenerate). `nρ` points in the radial direction and `nside` along each side (`2 nside` along a side closer to `c` than
`DUFFY_NEAR` × its length, with the foot of `c` inside it), the sinh map around the foot of `c` on the side keeping the
rule accurate to rounding as `c` approaches a side (measured down to 1e-15 from it in a unit square).
`G` must be positive definite, else an `ArgumentError` is thrown.
"""
function duffy_rule(c::NTuple{2, Float64}, rect::NTuple{4, Float64}, G::NTuple{3, Float64};
                    nρ::Int = DUFFY_NRHO, nside::Int = DUFFY_NSIDE)
    du = Float64[]; dv = Float64[]; w = Float64[]
    sizehint!(du, 4 * nρ * nside); sizehint!(dv, 4 * nρ * nside); sizehint!(w, 4 * nρ * nside)
    return _duffy_rule!(du, dv, w, c, rect, G, nρ, nside)
end

function _duffy_rule!(du, dv, w, c, rect, G, nρ, nside, counts = nothing)
    _duffy_check(G)
    ρ, wρ = _duffy_gl(nρ)
    empty!(du); empty!(dv); empty!(w)
    for i in 1:4
        p0, e, det, map, (τ, wτ) = _duffy_triangle(c, rect, G, i, nside)
        counts === nothing || (counts[i] = det == 0 ? 0 : nρ * length(τ))
        det == 0 && continue
        for j in eachindex(τ)
            dzu, dzv, wj = _duffy_side_point(p0, e, map, τ[j], wτ[j])
            for k in eachindex(ρ)
                x, y, wk = _duffy_ray_point(dzu, dzv, wj, det, ρ[k], wρ[k])
                push!(du, x); push!(dv, y); push!(w, wk)
            end
        end
    end
    return du, dv, w
end
