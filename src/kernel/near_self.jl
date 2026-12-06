# Self rows of the near traversal: the single layer at a target on the panel itself, an own node (w = 0) or an
# on-surface target of a TensorPanel, where the kernel 1/r is singular inside the panel. The row is the disjoint sum
#     ∫_rect (duffy_rule, kernel/duffy.jl) + ∫_{[0, 1]² \ rect} (the near traversal, near_walk.jl),
# rect a rectangle around the target inside its owned fine cell (k, l) (_self_region). In the cell the density is one
# polynomial (the cell's Lagrange bases through P, times s^pw), smooth along every ray of the polar rule, which so
# integrates it to rounding however close the target is to a side; a rectangle across cell ends would put the bases'
# kinks on the rays (the planar :scaled and :block rows: up to ~1e-4 of a cardinal row). The rectangle is the cell's
# physically shorter side whole (in the metric at the target) and along the longer an interval as long, centred on the
# target and clipped to the cell: the polar rule's triangles are never needles, however elongated the cell (the dyadic
# cells of a GCQ direction beside a Gauss-Legendre one reach aspects of 1e12). The rest of the panel goes down the
# traversal with the target's batch: rect is the target's exclusion (T.excl, for the self call only), whose boxes the
# walk drops for it, and a box overlapping it splits for that target alone (near_walk.jl), so its leaves tile [0, 1]²
# minus rect, while the boxes far from the batch's rectangles stay shared. The caller's T.excl is restored on every
# exit, an exception included: a rectangle left behind would be dropped silently by any later walk of the target.
#
# A target in the weighted edge segment [0, s₁] of a GCQ direction (the density's factor s^pw, pw ≠ 0, singular at
# s = 0): no rule node lies there, and a polyhedron or curved panel has no self row there (an ArgumentError, as their
# planar and curved rows). A TensorPanel target at a positive interior u0 ∈ (0, s₁) (an on-surface target, which the
# box engine integrates) gets a rectangle whose u-extent lies in [u0/2, min(s₁, 3u0/2)], a distance u0/2 from the edge,
# where u^pw times the polynomial is analytic along every ray (singular at twice a ray's length at least), sized by the
# same shorter-side rule inside that range; the endpoint u0 = 0 itself has none.

const SELF_BATCH = 64       # targets per walk of a panel's self rows (their kernel buffers, the walk's lists)

"""
    _self_seg(r, x, weighted, dir) -> k

The fine segment of rule r holding an owned target's parameter x (direction `dir`, 'u' or 'v', for the message). In
the weighted edge segment [0, s₁] (pw ≠ 0) an `ArgumentError`, unless `weighted` (a TensorPanel) and x > 0.
"""
function _self_seg(r::TensorRule1D, x::Float64, weighted::Bool, dir::Char)
    k = clamp(searchsortedlast(r.segs, (x, Inf)), 1, length(r.segs))
    if r.pw != 0 && r.segs[k][1] == 0
        weighted || throw(ArgumentError("self row: a target at $dir = $x lies in the weighted edge segment " *
                                        "[0, $(r.segs[k][2])] of its panel's rule in $dir, where the density's factor " *
                                        "$dir^pw is singular: no self row on a polyhedron or curved panel"))
        x > 0 || throw(ArgumentError("self row: a target at the edge $dir = 0 of a weighted rule (the singular end of " *
                                     "the density's factor $dir^pw) has no Duffy rectangle"))
    end
    return k
end

"""
    _self_cell(P, u0, v0) -> (k, l)

The owned fine cell (u segment, v segment) of a target on panel P at (u0, v0); an `ArgumentError` for a target in the
weighted edge segment of a GCQ direction, except at a positive parameter of a TensorPanel's (see the file's header).
"""
_self_cell(P::TensorPanel, u0::Real, v0::Real) = (_self_seg(P.ru, Float64(u0), true, 'u'), _self_seg(P.rv, Float64(v0), true, 'v'))
_self_cell(P::CurvedPanel, u0::Real, v0::Real) = (_self_seg(P.ru, Float64(u0), false, 'u'), _self_seg(P.rv, Float64(v0), false, 'v'))

"""
    _self_targets(P) -> _NearTargets

P's own nodes as owned targets of P (single layer: no normals): node (i, j) is target (i - 1) n_v + j, at its
parameters with w = 0, in its cell (_self_cell); no exclusions (_self_rows! holds the rectangles for its walk).
"""
function _self_targets(P::Union{TensorPanel, CurvedPanel})
    ru, rv = P.ru, P.rv
    nu, nv = length(ru.x), length(rv.x)
    ur = [u for u in ru.x for _ in 1:nv]; vr = repeat(rv.x, nu)
    cell = [_self_cell(P, ur[t], vr[t]) for t in eachindex(ur)]
    return _NearTargets(ur, vr, zeros(3, nu * nv), nothing, cell, fill(_NO_EXCL, nu * nv))
end

# the owned cell's span in one direction: fine segment k, or for x inside the weighted edge segment [0, s₁] (a
# TensorPanel's target) [x/2, min(s₁, 3x/2)]
function _self_span(r::TensorRule1D, k::Int, x::Float64)
    sa, sb = r.segs[k]
    r.pw != 0 && sa == 0 || return sa, sb
    x > 0 || throw(ArgumentError("self row: no Duffy rectangle at the edge of a weighted rule"))
    return x / 2, min(sb, 3x / 2)
end

"""
    _self_region(geom, ru, rv, k, l, u0, v0) -> (rect, G)

The Duffy rectangle rect = (u_a, u_b, v_a, v_b) of the target at (u0, v0) in its owned fine cell (k, l) of the panel
(geometry `geom`, rules ru, rv), and G = (E, F, G) the first fundamental form at the target: the cell's physically
shorter side (in G) whole, along the longer an interval of the same physical length centred on the target and
clipped to the cell; in a TensorPanel's weighted edge segment the span [u0/2, min(s₁, 3u0/2)] in place of the cell's
(see the file's header). An `ArgumentError` if the rectangle has no width (an interval below the parameters' ulp).
"""
function _self_region(g::_AffineGeom, ru::TensorRule1D, rv::TensorRule1D, k::Int, l::Int, u0::Float64, v0::Float64)
    ua, ub = _self_span(ru, k, u0); va, vb = _self_span(rv, l, v0)
    yu = g.a .+ v0 .* g.c; yv = g.b .+ u0 .* g.c
    G = (_dot3(yu, yu), _dot3(yu, yv), _dot3(yv, yv))
    rect = if (ub - ua)^2 * G[1] <= (vb - va)^2 * G[3]           # the u side the shorter: whole
        h = (ub - ua) * sqrt(G[1] / G[3]) / 2
        (ua, ub, max(va, v0 - h), min(vb, v0 + h))
    else
        h = (vb - va) * sqrt(G[3] / G[1]) / 2
        (max(ua, u0 - h), min(ub, u0 + h), va, vb)
    end
    rect[1] < rect[2] && rect[3] < rect[4] ||
        throw(ArgumentError("self row: the Duffy rectangle $rect of the target ($u0, $v0) has no width"))
    return rect, G
end

# radial points of a self row's Duffy rule: along a ray the density is a polynomial of degree nz_u + nz_v - 2 times
# smooth factors, and Gauss-Legendre is exact to degree 2 nρ - 1 ≥ nz_u + nz_v + 8 (ten over, as the planar rows);
# even, at least DUFFY_NRHO
_self_nrho(ru::TensorRule1D, rv::TensorRule1D) =
    (n = max(DUFFY_NRHO, cld(length(ru.z0) + length(rv.z0) + 9, 2)); n + isodd(n))

"""
    _self_duffy!(R, geom, ru, rv, t, u0, v0, k, l, rect, G, ws[, tu, tv]) -> R

R[:, t, :] += ∫_rect φ_i(u) φ_j(v) J / (4π r) du dv for the target at (u0, v0) on the panel (geometry `geom`, rules ru,
rv; w = 0), rect ⊂ its cell (k, l) and G from _self_region, by duffy_rule's points and weights (_self_nrho radial,
DUFFY_NSIDE along a side, twice that along a near one; the same, bit for bit) contracted triangle by triangle. The
rectangle's sides are axis-aligned in the parameters, so on the triangle of a side along u every ray has
v = v0 + ρ p0_v, and on one along v, u = u0 + ρ p0_u: that direction's basis (times its s^pw) is formed at the nρ radial
points of the triangle only, and the other's, at every point, is summed over the side's points per radial point,
C[:, m] = Σ_j f_mj ℓ(point mj). The four triangles' blocks, u's in U (nz_u × 4 nρ) and v's in V (nz_v × 4 nρ), give
M = U Vᵀ, then P_kᵀ M P_l into the node basis (one segment pair: no other cell's polynomial). Against forming both
bases at every point and adding their outer product (as the planar self rows did), half the basis evaluations and no
per-point outer product: the Duffy part of the cube nlev 4's self rows ~2× faster on genoa, the rows moved by rounding
(~1e-16 of Σ|row|). On a parallelogram (c = 0) the map's step is linear, |step(ρ q)| = ρ |step(q)|,
and the ρ of the polar Jacobian cancels the ρ of r: the kernel is formed once per side point, not at every point. The
products are _fma_mul!'s (entries that depend on their own row and column alone), into the task's buffers, and the
last is added to R: nothing here depends on the batch, and nothing is allocated (given the rules' near tables tu, tv,
whose lookup allocates; _self_rows! looks them up once).
"""
function _self_duffy!(R::AbstractArray{Float64, 3}, g::_AffineGeom, ru::TensorRule1D, rv::TensorRule1D, t::Int,
                      u0::Float64, v0::Float64, k::Int, l::Int, rect::NTuple{4, Float64}, G::NTuple{3, Float64},
                      ws::_NearWS, tu::_TensorNearTables = _tensor_near_tables(ru)::_TensorNearTables,
                      tv::_TensorNearTables = _tensor_near_tables(rv)::_TensorNearTables)
    nzu, nzv = length(ru.z0), length(rv.z0); nbu, nbv = size(ru.P, 2), size(rv.P, 2)
    nρ = _self_nrho(ru, rv); nk = 4nρ
    E, F, Gg = G
    (E > 0 && E * Gg > F^2) || throw(ArgumentError("duffy_rule: the first fundamental form G must be positive definite"))
    ρs, wρ = _duffy_gl(nρ)
    τ1, wτ1 = _duffy_gl(DUFFY_NSIDE); τ2, wτ2 = _duffy_gl(2DUFFY_NSIDE)
    (sa, sb), (ta, tb) = ru.segs[k], rv.segs[l]
    xu = u0 - sa; hu = sb - sa; xv = v0 - ta; hv = tb - ta     # the target in its segments' coordinates
    J0 = g.c == (0.0, 0.0, 0.0) ? _jac(g, 0.0, 0.0) : NaN      # a parallelogram's J is the same at every point
    U = ws.Bu; V = ws.Bv; ℓ = ws.du
    length(U) < nzu * nk && resize!(U, nzu * nk)
    length(V) < nzv * nk && resize!(V, nzv * nk)
    length(ℓ) < max(nzu, nzv) && resize!(ℓ, max(nzu, nzv))
    fill!(view(U, 1:nzu * nk), 0.0); fill!(view(V, 1:nzv * nk), 0.0)  # (a side through the target leaves its block 0)
    ua, ub, va, vb = rect
    corners = ((ua, va), (ub, va), (ub, vb), (ua, vb))
    for i in 1:4
        p = corners[i]; q = corners[mod1(i + 1, 4)]
        p0 = (p[1] - u0, p[2] - v0); e = (q[1] - p[1], q[2] - p[2])
        det = abs(p0[1] * e[2] - p0[2] * e[1])           # twice the triangle's area, the Jacobian of (ρ, t) ↦ c + ρ (p0 + t e)
        det == 0 && continue
        tstar, s, a, b, near = _duffy_side(p0, e, G, det)
        τ, wτ = near ? (τ2, wτ2) : (τ1, wτ1)
        col = (i - 1) * nρ
        if e[2] == 0                                     # along u: v on the rays is v0 + ρ p0_v
            _self_triangle!(U, V, col, ℓ, g, u0, v0, p0, e, det, true, ru, xu, hu, rv, xv, hv, ρs, wρ, τ, wτ,
                            tstar, s, a, b, J0)
        else                                             # along v: u on the rays is u0 + ρ p0_u
            _self_triangle!(V, U, col, ℓ, g, u0, v0, p0, e, det, false, rv, xv, hv, ru, xu, hu, ρs, wρ, τ, wτ,
                            tstar, s, a, b, J0)
        end
    end
    # M = U Vᵀ (nz_u × nz_v), PM = P_kᵀ M (nb_u × nz_v), Q = PM P_lᵀ (nb_u × nb_v), into the task's buffers
    length(ws.M) < nzu * nzv && resize!(ws.M, nzu * nzv)
    length(ws.PM) < nbu * nzv && resize!(ws.PM, nbu * nzv)
    length(ws.A2) < nbu * nbv && resize!(ws.A2, nbu * nbv)
    _fma_mul!(ws.M, 0, nzu, U, 0, nzu, V, 0, nzv, 1, nzu, nzv, nk)
    _fma_mul!(ws.PM, 0, nbu, tu.pk[k], 0, nbu, ws.M, 0, 1, nzu, nbu, nzv, nzu)
    _fma_mul!(ws.A2, 0, nbu, ws.PM, 0, nbu, tv.pk[l], 0, nbv, 1, nbu, nbv, nzv)
    Q = ws.A2
    @inbounds for j in 1:nbv, i in 1:nbu
        R[i, t, j] += Q[i + (j - 1) * nbu]
    end
    return R
end

# One triangle (the target, a side) of _self_duffy!: the side runs along the point direction p (rule rp, the target at
# xp of a segment of length hp), and on every ray the radial direction q (rq, xq, hq) is the target's plus ρ p0_q.
# Columns col + 1 … col + nρ: of Qm (nz_q × ·) the q basis at the radial points times q^pw, of Pm (nz_p × ·) the sums
# over the side's points of the p basis times the rest of the integrand, f = w J s_p^pw / (4π r), w = wρ ρ wτ det (the
# side's weights from duffy_rule's map: t = t* + s sinh(a + (b - a) τ)).
function _self_triangle!(Pm::Vector{Float64}, Qm::Vector{Float64}, col::Int, ℓ::Vector{Float64}, g::_AffineGeom,
                         u0::Float64, v0::Float64, p0, e, det::Float64, alongu::Bool, rp::TensorRule1D, xp::Float64,
                         hp::Float64, rq::TensorRule1D, xq::Float64, hq::Float64, ρs, wρ, τ, wτ, tstar::Float64,
                         s::Float64, a::Float64, b::Float64, J0::Float64)
    nρ = length(ρs); nzp, nzq = length(rp.z0), length(rq.z0)
    q0 = alongu ? p0[2] : p0[1]; qr = alongu ? v0 : u0; pr = alongu ? u0 : v0
    @inbounds for m in 1:nρ
        dq = ρs[m] * q0
        c0 = (col + m - 1) * nzq
        sm = _barycentric!(view(Qm, c0 + 1:c0 + nzq), rq.z0, rq.bw, 2 * (xq + dq) / hq - 1)
        f = (rq.pw == 0 ? 1.0 : (qr + dq)^rq.pw) / sm
        for i in 1:nzq
            Qm[c0 + i] *= f
        end
    end
    lp = view(ℓ, 1:nzp)
    @inbounds for j in eachindex(τ)
        x = a + (b - a) * τ[j]
        tj = tstar + s * sinh(x); wj = wτ[j] * (b - a) * s * cosh(x)
        dzu = p0[1] + tj * e[1]; dzv = p0[2] + tj * e[2]
        ray = !isnan(J0)                                 # c = 0: the kernel once per ray, the ρ's cancelled
        kq = ray ? wj * det * J0 / (4π * _norm3(_step(g, u0, v0, dzu, dzv))) : 0.0
        for m in 1:nρ
            du = ρs[m] * dzu; dv = ρs[m] * dzv
            f = ray ? wρ[m] * kq :
                wρ[m] * wj * ρs[m] * det * _jac(g, u0 + du, v0 + dv) / (4π * _norm3(_step(g, u0, v0, du, dv)))
            dp = alongu ? du : dv
            rp.pw == 0 || (f *= (pr + dp)^rp.pw)
            f /= _barycentric!(lp, rp.z0, rp.bw, 2 * (xp + dp) / hp - 1)
            c0 = (col + m - 1) * nzp
            for i in 1:nzp
                Pm[c0 + i] += f * lp[i]
            end
        end
    end
    return nothing
end

"""
    _self_rows!(R, geom, ru, rv, T, ws; tix, η_leaf = 1, max_depth = 120, panel = 0) -> R

R[:, t, :] += the single-layer rows of the panel (geometry `geom`, rules ru, rv) at the targets `tix` of T (default
all), R as _near_rows!'s (nb_u × all targets × nb_v). An owned target (T.cell[t] ≠ (0, 0): on the panel at
(T.ur[t], T.vr[t]) with w = 0, in that fine cell) gets its self row: its Duffy rectangle and metric are formed once
(_self_region), the rectangle is its exclusion T.excl[t] while the rest of the panel is walked with the batch, and
_self_duffy! adds the rectangle. Any other target gets its near row (_near_rows!, with its own T.excl[t]). The owned
targets' entries of T.excl belong to the call: all owned targets are checked and their rectangles formed before any
is written, and the caller's entries are restored on every exit, an exception in the walk included, so that T serves
later rows as it came (T's other fields are only read). The cells are taken as given: the weighted-segment guard (no
self row in the weighted edge segment of a polyhedron or curved panel, none at a TensorPanel's edge) is _self_cell's,
so T.cell must come from it (_self_targets does). The walk takes the targets in batches of SELF_BATCH, in the order of
`tix`; `ws` one task's workspace.
"""
function _self_rows!(R::AbstractArray{Float64, 3}, g::_AffineGeom, ru::TensorRule1D, rv::TensorRule1D, T::_NearTargets,
                     ws::_NearWS; tix::Vector{Int} = collect(eachindex(T.ur)), η_leaf::Real = 1.0, max_depth::Int = 120,
                     panel::Int = 0)
    # the owned targets' rectangles and metrics (reg[i] for tix[i]), all of them before T is touched
    reg = Vector{Tuple{NTuple{4, Float64}, NTuple{3, Float64}}}(undef, length(tix))
    for (i, t) in enumerate(tix)
        T.cell[t] == (0, 0) && continue
        T.w[1, t] == 0 && T.w[2, t] == 0 && T.w[3, t] == 0 ||
            throw(ArgumentError("_self_rows!: the owned target $t lies off the panel (w ≠ 0)"))
        reg[i] = _self_region(g, ru, rv, T.cell[t][1], T.cell[t][2], T.ur[t], T.vr[t])
    end
    saved = T.excl[tix]                          # (before any write: a target listed twice gets the caller's entry)
    try
        for (i, t) in enumerate(tix)
            T.cell[t] == (0, 0) || (T.excl[t] = reg[i][1])
        end
        batch = _near_take!(ws)
        for i in 1:SELF_BATCH:length(tix)
            empty!(batch); append!(batch, view(tix, i:min(i + SELF_BATCH - 1, length(tix))))
            _near_rows!(R, g, ru, rv, T, ws, Val(:sl); tix = batch, η_leaf, max_depth, panel)
        end
        _near_give!(ws, batch)
    finally
        for (i, t) in enumerate(tix)
            T.cell[t] == (0, 0) || (T.excl[t] = saved[i])
        end
    end
    tu = _tensor_near_tables(ru)::_TensorNearTables; tv = _tensor_near_tables(rv)::_TensorNearTables
    for (i, t) in enumerate(tix)
        T.cell[t] == (0, 0) && continue
        (k, l), u0, v0 = T.cell[t], T.ur[t], T.vr[t]
        _self_duffy!(R, g, ru, rv, t, u0, v0, k, l, reg[i]..., ws, tu, tv)
    end
    return R
end
