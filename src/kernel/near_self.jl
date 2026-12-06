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
const SELF_BLOCK = 256      # Duffy points per block of the contraction, so that their bases stay in cache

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
    _self_duffy!(R, geom, ru, rv, t, u0, v0, k, l, rect, G, ws) -> R

R[:, t, :] += ∫_rect φ_i(u) φ_j(v) J / (4π r) du dv for the target at (u0, v0) on the panel (geometry `geom`, rules ru,
rv; w = 0), rect ⊂ its cell (k, l) and G from _self_region: duffy_rule's points (_self_nrho radial, DUFFY_NSIDE along
a side, twice that along a near one) as offsets from the target, r = |the map's step| from them; the cell's Lagrange
bases at the points (one segment pair: no other cell's polynomial), M = Σ_points w J/(4π r) s^pw ℓ_u ℓ_vᵀ by GEMMs over
blocks of SELF_BLOCK points, and P_kᵀ M P_l into the node basis. `ws` holds the buffers.
"""
function _self_duffy!(R::AbstractArray{Float64, 3}, g::_AffineGeom, ru::TensorRule1D, rv::TensorRule1D, t::Int,
                      u0::Float64, v0::Float64, k::Int, l::Int, rect::NTuple{4, Float64}, G::NTuple{3, Float64},
                      ws::_NearWS)
    nzu, nzv = length(ru.z0), length(rv.z0); nbu = size(ru.P, 2)
    du, dv, w = duffy_rule!(ws.du, ws.dv, ws.dw, (u0, v0), rect, G; nρ = _self_nrho(ru, rv))
    (sa, sb), (ta, tb) = ru.segs[k], rv.segs[l]
    xu = u0 - sa; hu = sb - sa; xv = v0 - ta; hv = tb - ta     # the target in its segments' coordinates
    J0 = g.c == (0.0, 0.0, 0.0) ? _jac(g, 0.0, 0.0) : NaN      # a parallelogram's J is the same at every point
    length(ws.Bu) < nzu * SELF_BLOCK && resize!(ws.Bu, nzu * SELF_BLOCK)
    length(ws.Bv) < nzv * SELF_BLOCK && resize!(ws.Bv, nzv * SELF_BLOCK)
    M = _near_buf(ws.M, nzu, nzv)
    fill!(M, 0.0)
    np = length(w)
    for p0 in 1:SELF_BLOCK:np
        nc = min(SELF_BLOCK, np - p0 + 1)
        @inbounds for q in 1:nc
            i = p0 + q - 1
            u = u0 + du[i]; v = v0 + dv[i]
            f = w[i] * (isnan(J0) ? _jac(g, u, v) : J0) / (4π * _norm3(_step(g, u0, v0, du[i], dv[i])))
            ru.pw == 0 || (f *= u^ru.pw)
            rv.pw == 0 || (f *= v^rv.pw)
            bu = view(ws.Bu, (q - 1) * nzu + 1:q * nzu); bv = view(ws.Bv, (q - 1) * nzv + 1:q * nzv)
            fu = f / _barycentric!(bu, ru.z0, ru.bw, 2 * (xu + du[i]) / hu - 1)
            fv = 1 / _barycentric!(bv, rv.z0, rv.bw, 2 * (xv + dv[i]) / hv - 1)
            for a in 1:nzu
                bu[a] *= fu
            end
            for b in 1:nzv
                bv[b] *= fv
            end
        end
        mul!(M, reshape(view(ws.Bu, 1:nzu * nc), nzu, nc), transpose(reshape(view(ws.Bv, 1:nzv * nc), nzv, nc)), 1.0, 1.0)
    end
    tu, tv = _tensor_near_tables(ru), _tensor_near_tables(rv)
    PM = _near_buf(ws.PM, nbu, nzv)
    mul!(PM, tu.pk[k], M)
    # P_kᵀ M P_l into a buffer of this target's own, then added to its row: no product writes into R, whose layout
    # depends on the batch (every product here has the shapes and operands of the target alone)
    nbv = size(rv.P, 2)
    Q = _near_buf(ws.A2, nbu, nbv)
    mul!(Q, PM, transpose(tv.pk[l]))
    @inbounds for j in 1:nbv, i in 1:nbu
        R[i, t, j] += Q[i, j]
    end
    return R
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
    for (i, t) in enumerate(tix)
        T.cell[t] == (0, 0) && continue
        (k, l), u0, v0 = T.cell[t], T.ur[t], T.vr[t]
        _self_duffy!(R, g, ru, rv, t, u0, v0, k, l, reg[i]..., ws)
    end
    return R
end
