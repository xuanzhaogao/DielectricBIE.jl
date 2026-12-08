# SCTL.jl backends of the dielectric operator (`using SCTL`):
#   SCTLFarField            node-rule D^T by SCTL's ParticleFMM (PVFMM, OpenMP, no MPI), tree kept across applications;
#   SCTLFarField + SCTLNearQuad   the whole D^T by SCTL's BoundaryIntegralOp on a QuadElemList (FlatPanel interfaces);
#   sctl_gl_corrections     SCTL's near and Duffy self rows of GL×GL panels as a sparse correction (any far field): all
#                           of SCTLNearCorrection, the GL panels of GCQNearQuad (TensorPanel and CurvedPanel
#                           interfaces; their GCQ panels' rows are DielectricBIE's, in Julia);
#   sctl_near_list          SCTL's classification as Julia data;
#   SCTLPotential           the off-surface single-layer potential by SCTL's BoundaryIntegralOp.
module DielectricBIESCTLExt

using DielectricBIE
using SCTL
using LinearAlgebra
using SparseArrays

import DielectricBIE: far_field_operator, apply_far!, _dt_parts
using DielectricBIE: DielectricInterface, FlatPanel, SCTLFarField, SCTLNearQuad, num_points, all_weights,
                     _interface_targets_normals, _close_nodes, _close_direct!, _gl_diam

# PVFMM's gradients (Laplace3D_FxdU) lose about 1.5 digits relative to the requested accuracy: ask for 2 more
const _EXTRA_DIGITS = 2
_digits(tol::Real) = clamp(ceil(Int, -log10(tol)) + _EXTRA_DIGITS, 1, 15)

# ---- far field: ParticleFMM with Laplace3D_FxdU, sources = targets = the nodes ----

struct SCTLDTFar
    fmm::ParticleFMM{Laplace3D_FxdU}
    sources::Matrix{Float64}
    weights::Vector{Float64}
    norms::Matrix{Float64}
    close::Vector{Int}   # nodes summed directly instead of by PVFMM (SCTLFarField's `close`)
    F::Matrix{Float64}   # 1 × N density buffer
    G::Matrix{Float64}   # 3 × N gradient buffer
end

function far_field_operator(far::SCTLFarField, interface::DielectricInterface)
    X, Nrm = _interface_targets_normals(interface)
    X = Matrix{Float64}(X); n = size(X, 2)
    fmm = ParticleFMM(Laplace3D_FxdU(); digits = _digits(far.tol))
    set_sources!(fmm, X)
    set_targets!(fmm, X)
    # close pairs: through ParticleFMM when it sums them at full precision (SCTL.has_feature(:EXACT_NEAR)), else directly
    close = (far.close === nothing && SCTL.has_feature(:EXACT_NEAR)) ? 0.0 : far.close
    return SCTLDTFar(fmm, X, Vector{Float64}(all_weights(interface)), Matrix{Float64}(Nrm), _close_nodes(X, close),
                     Matrix{Float64}(undef, 1, n), Matrix{Float64}(undef, 3, n))
end

# SCTL's Laplace3D_FxdU is ∇_x 1/(4π|x-y|) = -(x-y)/(4π r³) (zero at r = 0), so D^T = -n·U.
function apply_far!(Y::AbstractMatrix, f::SCTLDTFar, X::AbstractMatrix)
    n = length(f.weights)
    for k in axes(X, 2)
        @inbounds for i in 1:n
            f.F[1, i] = f.weights[i] * X[i, k]
        end
        f.F[1, f.close] .= 0
        set_density!(f.fmm, f.F)
        fmm_evaluate!(f.G, f.fmm)
        Threads.@threads for i in 1:n
            @inbounds Y[i, k] = -(f.norms[1, i] * f.G[1, i] + f.norms[2, i] * f.G[2, i] + f.norms[3, i] * f.G[3, i])
        end
    end
    return _close_direct!(Y, X, f.sources, f.norms, f.weights, f.close)
end

# ---- whole operator: BoundaryIntegralOp on QuadElemLists ----

struct SCTLDTOp
    op::BoundaryIntegralOp{Laplace3D_FxdU}
    perm::Vector{Int}      # SCTL node k is DielectricBIE node perm[k]
    x::Vector{Float64}
    y::Vector{Float64}
end

const _SCTL_ORDERS = (4, 8, 12, 16, 20)

# The FlatPanels of `interface` as SCTL QuadElemLists, one per quadrature order (ascending), with `perm[k]` the
# DielectricBIE node of the list's node k. The nodes are the same tensor Gauss-Legendre points in the same order
# (checked). `what` names the caller in errors; `orders` restricts the orders (SCTL's element quadratures).
function _sctl_groups(interface::DielectricInterface, what::AbstractString; orders = nothing)
    all(p -> p isa FlatPanel, interface.panels) ||
        throw(ArgumentError("$what needs a FlatPanel interface (use GCQNearQuad or another NearQuadrature " *
                            "for TensorPanel interfaces)"))
    offs = cumsum([0; [num_points(p) for p in interface.panels]])
    groups = NamedTuple{(:order, :ids, :elist, :perm), Tuple{Int, Vector{Int}, QuadElemList, Vector{Int}}}[]
    for q in sort!(unique(p.n_quad for p in interface.panels))
        orders === nothing || q in orders ||
            throw(ArgumentError("$what needs n_quad in $orders, the interface has n_quad = $q"))
        ids = findall(p -> p.n_quad == q, interface.panels)
        el = QuadElemList(q, length(ids)) do e, u, v
            a, b, c, d = interface.panels[ids[e]].corners
            cc = (a .+ b .+ c .+ d) ./ 4
            collect(cc .+ (b .- a) .* (u - 0.5) .+ (d .- a) .* (v - 0.5))
        end
        X = first(node_coord(el))
        perm = Int[]
        for (e, pid) in enumerate(ids)
            p = interface.panels[pid]
            for t in 1:q^2
                k = (e - 1) * q^2 + t
                maximum(abs, X[:, k] .- p.points[t]) <= 1e-12 * max(1.0, maximum(abs, p.points[t])) ||
                    error("panel $pid: nodes do not match SCTL's QuadElemList nodes (not a parallelogram panel?)")
                push!(perm, offs[pid] + t)
            end
        end
        push!(groups, (order = q, ids = ids, elist = el, perm = perm))
    end
    return groups
end

function _dt_parts(far::SCTLFarField, near::SCTLNearQuad, interface::DielectricInterface)
    tol = something(near.tol, far.tol)
    # the operator's FMM loses digits as ParticleFMM's does (6e-7 at accuracy 1e-8 with 288k nodes)
    op = BoundaryIntegralOp(Laplace3D_FxdU(); trg_normal_dot_prod = true, accuracy = tol / 10.0^_EXTRA_DIGITS)
    groups = _sctl_groups(interface, "SCTLNearQuad"; orders = _SCTL_ORDERS)
    # SCTL orders the nodes by list name, then element
    for g in groups
        add_elem_list!(op, g.elist, "q" * lpad(g.order, 2, '0'))
    end
    @assert elem_list_names(op) == ["q" * lpad(g.order, 2, '0') for g in groups]
    perm = reduce(vcat, [g.perm for g in groups])
    _, Nrm = _interface_targets_normals(interface)
    set_target_normal!(op, Nrm[:, perm])
    setup!(op)
    n = length(perm)
    return SCTLDTOp(op, perm, Vector{Float64}(undef, n), Vector{Float64}(undef, n)), nothing
end

# ---- SCTLNearCorrection: every panel (or the panels `sources`) by the GL routine below ----

DielectricBIE.near_corrections(q::DielectricBIE.SCTLNearCorrection, interface::DielectricInterface) =
    DielectricBIE.sctl_gl_corrections(interface, eachindex(interface.panels); tol = q.tol)
DielectricBIE.near_corrections(q::DielectricBIE.SCTLNearCorrection, interface::DielectricInterface,
                               sources::AbstractVector{<:Integer}) =
    DielectricBIE.sctl_gl_corrections(interface, sources; tol = q.tol)

# dielectric_operator with SCTLNearCorrection and any far field: the far operator a matched build makes (FMM3D's:
# _matched_fmm3d_far), then SCTL's blocks with the node rule subtracted under its policy, as one BlockCorrection
function _dt_parts(far::DielectricBIE.FarField, q::DielectricBIE.SCTLNearCorrection, interface::DielectricInterface)
    F = DielectricBIE._matched_far(far, interface)
    X, Nrm = DielectricBIE._node_coords(interface)
    n = size(X, 2)
    tsl, blocks = DielectricBIE._sctl_gl_blocks(interface, eachindex(interface.panels), :dt, X, Nrm,
                                                DielectricBIE._node_owners(interface); tol = q.tol,
                                                policy = DielectricBIE.node_rule_policy(F))
    return F, DielectricBIE._block_correction(n, n, tsl, DielectricBIE.panel_column_ranges(interface), blocks)
end

# ---- SCTL elements of panels ----

# A panel's parametrization over [0,1]^2 and the parameters of its nodes in u and in v; nodes are ordered with v
# fastest (as QuadElemList's).
function _panel_param(P::FlatPanel)
    a, b, c, d = P.corners
    cc = (a .+ b .+ c .+ d) ./ 4
    x = (P.gl_xs .+ 1) ./ 2
    return (u, v) -> collect(cc .+ (b .- a) .* (u - 0.5) .+ (d .- a) .* (v - 0.5)), x, x
end
_panel_param(P::DielectricBIE.TensorPanel) = (u, v) -> collect(P.anchor .+ DielectricBIE.tensor_lpoint(P, u, v)), P.ru.x, P.rv.x
_panel_param(P::DielectricBIE.CurvedPanel) = (u, v) -> collect(P.anchor .+ DielectricBIE.curved_lpoint(P, u, v)), P.ru.x, P.rv.x

# ---- the GL routine: SCTL's near and Duffy self rows for GL×GL panels ----
#
# Every GL×GL source panel is one SCTL element over its parameter square, with the panel's map (its geometry is SCTL's
# order-p interpolant of it). When the panel's node count n per direction is an SCTL order (p = n) the element's nodes
# are the panel's; otherwise (flat panels) the element is a proxy of the next order and the density is interpolated to
# its nodes. SCTL's near list (radius sized for the panel's own n-point rule) and near_blocks give the accurate blocks;
# SCTL matches a target to an element node by exact equality, so the panel's own nodes are passed with the element
# nodes' coordinates (equal to rounding) and get the Duffy self rows. The correction is that block minus the node rule.

# the unit normal of node j of a panel
_gl_normal(P::Union{FlatPanel, DielectricBIE.TensorPanel}, j) = P.normal
_gl_normal(P::DielectricBIE.CurvedPanel, j) = P.normals[j]

# SCTL's near radius (QuadElemList::GetFarFieldNodes) of an element with nodes `xn` (in [0, 1]) in each direction
# and constant tangent lengths Lu, Lv, for the accuracy ellipse of the nu- and nv-point Gauss-Legendre rules at tol:
# node (i, j) gets max(d_u(xn[i]) Lu, d_v(xn[j]) Lv), d the parameter distance from the node to the ellipse of
# ρ = (64 / (15 tol))^(1 / 2n) (foci 0 and 1), tol clamped to 2^-53 as SCTL does. For proxies of affine panels: SCTL's
# own radius is that of the element's order, and asking far_field_nodes for the n-point rule's ρ through a smaller
# tol stops at the clamp.
function _sctl_radius(xn, nu::Integer, nv::Integer, Lu::Real, Lv::Real, tol::Real)
    function dist(n)
        t = max(tol, 2.0^-53)
        ρ = (64 / (15 * t))^(1 / (2n))
        a = (ρ - 1 / ρ) / 4; b = (ρ + 1 / ρ) / 4
        return map(xn) do x
            c = 4 * b * (x - 0.5)
            abs(c) <= 1 ? a * sqrt(1 + (a^2 / b^2 - 1) * c^2) : b - abs(x - 0.5)
        end
    end
    du = dist(nu); dv = dist(nv)
    return [max(du[i] * Lu, dv[j] * Lv) for i in eachindex(xn) for j in eachindex(xn)]
end

# the tangent lengths |∂X/∂u|, |∂X/∂v| of an affine panel's map (_panel_param)
_gl_tangents(P::FlatPanel) = (norm(collect(P.corners[2] .- P.corners[1])), norm(collect(P.corners[4] .- P.corners[1])))
_gl_tangents(P::DielectricBIE.TensorPanel) = (P.Lu * norm(collect(P.eu)), P.Lv * norm(collect(P.ev)))

# the SCTL elements of the panels `sources`, one QuadElemList per order (ascending): per element its panel `ids[e]`,
# whether it is the panel (`direct`) or a proxy (`interp`: panel nodes -> element nodes), the sign `sgn` of SCTL's
# normal (∂u × ∂v) against the panel's, and per node its coordinates (columns of X) and near radius
function _gl_elements(interface::DielectricInterface, sources, tol::Real, what::AbstractString)
    tol > 0 || throw(ArgumentError("$what: tol must be positive"))
    ps = interface.panels
    info = map(unique(sources)) do k
        P = ps[k]
        is_gl_panel(P) || throw(ArgumentError("$what: panel $k is not a GL×GL panel (it has a GCQ rule)"))
        check_gl_aspect(P, Int(k))
        f, xu, xv = _panel_param(P)
        nu, nv = length(xu), length(xv)
        max(nu, nv) <= last(_SCTL_ORDERS) ||
            throw(ArgumentError("$what: panel $k has $(max(nu, nv)) nodes per direction, above SCTL's largest order " *
                                "$(last(_SCTL_ORDERS))"))
        direct = nu == nv && nu in _SCTL_ORDERS
        P isa DielectricBIE.CurvedPanel && !direct &&
            throw(ArgumentError("$what: panel $k is a CurvedPanel with $nu × $nv nodes; it needs the same number in " *
                                "u and v, one of SCTL's orders $(_SCTL_ORDERS)"))
        p = direct ? nu : _SCTL_ORDERS[findfirst(>=(max(nu, nv)), _SCTL_ORDERS)]
        (k = Int(k), f = f, xu = xu, xv = xv, p = p, direct = direct)
    end
    groups = []
    for p in sort!(unique([i.p for i in info]))
        mine = filter(i -> i.p == p, info)
        el = QuadElemList(p, length(mine)) do e, u, v
            mine[e].f(u, v)
        end
        X, N = node_coord(el)
        rg(e) = (e - 1) * p^2 + 1:e * p^2
        # the near radius of the panel's own node rule (the far field): SCTL's for an element that is the panel; for a
        # proxy (order p above the panel's nu, nv nodes) SCTL's formula with the nu- and nv-point rules' ellipses
        xn = param_nodes(p)
        radius = zeros(size(X, 2))
        rs = any(i -> i.direct, mine) ? far_field_nodes(el; tol).radius : nothing
        for (e, i) in enumerate(mine)
            radius[rg(e)] .= i.direct ? rs[rg(e)] :
                             _sctl_radius(xn, length(i.xu), length(i.xv), _gl_tangents(ps[i.k])..., tol)
        end
        sgn = zeros(length(mine))
        interp = Vector{Union{Nothing, Matrix{Float64}}}(nothing, length(mine))
        for (e, i) in enumerate(mine)
            P = ps[i.k]
            if i.direct
                d = maximum(t -> norm(X[:, rg(e)[t]] .- collect(P.points[t])), 1:p^2)
                d <= 1e-13 * _gl_diam(P) ||
                    throw(ArgumentError("$what: panel $(i.k): its nodes are not those of SCTL's order-$p element " *
                                        "(off by $d): not Gauss-Legendre nodes?"))
            else
                interp[e] = kron(lagrange_interp_matrix(i.xu, xn), lagrange_interp_matrix(i.xv, xn))
            end
            # (a proxy is flat: its normal is the panel's at any node)
            sgn[e] = sign(sum(dot(N[:, rg(e)[t]], collect(_gl_normal(P, i.direct ? t : 1))) for t in 1:p^2))
        end
        push!(groups, (order = p, ids = [i.k for i in mine], direct = [i.direct for i in mine], elist = el, X = X,
                       radius = radius, sgn = sgn, interp = interp))
    end
    return groups
end

# SCTL's near list of a group's elements for targets Xt, keeping the pairs (e, t) with keep(e, t)
function _gl_near_list(g, Xt, keep = nothing)
    nl = near_list(g.X, g.radius, g.order^2, Xt)
    keep === nothing && return nl
    ptr = [1]; trg = Int[]
    for e in eachindex(g.ids)
        for t in near_targets(nl, e)
            keep(e, t) && push!(trg, t)
        end
        push!(ptr, length(trg) + 1)
    end
    return NearList(ptr, trg, nl.ntrg)
end

# the accurate blocks of a group with DielectricBIE's sign (`sign_row(e, t)`: the sign of SCTL's row of target t),
# times the proxies' density maps, the node rule subtracted in place (`sub!(e, ts, A)`): per element its near targets
# and correction
function _gl_blocks(g, nl, blocks, sign_row, sub!)
    out = Vector{Tuple{Vector{Int}, Matrix{Float64}}}(undef, length(g.ids))
    DielectricBIE._blas_single() do
        Threads.@threads :dynamic for e in eachindex(g.ids)
            ts = collect(near_targets(nl, e))
            A = blocks[e] .* [sign_row(e, t) for t in ts]
            g.interp[e] === nothing || (A = A * g.interp[e])
            out[e] = (ts, sub!(e, ts, A))
        end
    end
    return out
end

"""
    _sctl_gl_blocks(interface, gl, kernel, X, Nrm, owners; tol, policy) -> (tsl, blocks)

SCTL's near and Duffy self rows of the GL×GL panels `gl` (panel indices) at the targets X (3 × m; their normals Nrm
for Dᵀ, `nothing` otherwise), minus DielectricBIE's node rule under `policy` (_sub_node_rule!), as per-panel blocks:
tsl[k] the targets near panel k (sorted, SCTL's near list), blocks[k] = tsl[k] × its nodes; the other panels empty.
`kernel = :dt` (Dᵀ at the nodes), `:d` (the double layer at the nodes, `laplace3d_D_fmm3d`'s sign) or `:sl` (the single
layer at any targets). `owners[t]`: the panel nodes target t lies on (DielectricBIE._Owner). SCTL matches a target to
an element node by exact equality, so a target on a node of a panel that is its own SCTL element is passed to that
element with the element's node coordinates (equal to rounding; its Duffy self row), each element its own copy: the
owners of one target (a coordinate shared by panels) may have different copies, and their order does not matter
(_gl_elem_targets); every other element near it sees the target's common coordinate X, at which the node rule is
formed too. On a node of a proxy element (whose nodes are not the panel's) the single layer has no self row (an
ArgumentError, before any row). Dᵀ and D vanish at a flat panel's targets in its plane, certified (Codex P3 item 2,
rulings R-jj, R-nn, R-rr; flat panels: FlatPanels, TensorPanels and polyhedron panels): its own nodes (by ownership)
and the targets whose height above it, n·(x - y₁) from exact coordinate differences (never scaled by their distance
from the origin), lies within the mesh's rounding floor hb (2^-48 × the nodes' coordinate extent or magnitude,
_snap_floor), with, for Dᵀ, a parallel normal. Such a target's accurate row is 0: it is left out where its node-rule
term is zero too (an axis-aligned panel's), else its row is -(node rule), which cancels the far sum's term of the
pair; any target above hb (a resolved gap) gets SCTL's row.
"""
function DielectricBIE._sctl_gl_blocks(interface::DielectricInterface, gl::AbstractVector{<:Integer}, kernel::Symbol,
                                       X::AbstractMatrix, Nrm, owners::AbstractVector; tol::Real,
                                       policy::DielectricBIE._NodeRulePolicy)
    kernel in (:dt, :d, :sl) || throw(ArgumentError("_sctl_gl_blocks: kernel must be :dt, :d or :sl, got :$kernel"))
    what = kernel === :sl ? "sctl_gl_potential_corrections" : "sctl_gl_corrections"
    ps = interface.panels
    tsl = [Int[] for _ in ps]; blks = [zeros(0, num_points(P)) for P in ps]
    isempty(gl) && return tsl, blks
    X = Matrix{Float64}(X); m = size(X, 2)
    length(owners) == m || throw(DimensionMismatch("_sctl_gl_blocks: $(length(owners)) owner lists for $m targets"))
    kernel === :dt && (Nrm === nothing || size(Nrm) != size(X)) &&
        throw(DimensionMismatch("_sctl_gl_blocks: Dᵀ needs a normal per target"))
    groups = _gl_elements(interface, gl, tol, what)
    elem = Dict(k => (gi, e) for (gi, g) in enumerate(groups) for (e, k) in enumerate(g.ids))
    owns(t, k) = DielectricBIE._owns(owners[t], k)
    hb = DielectricBIE._snap_floor(ps)          # the mesh's rounding floor: a height within it is in the plane (R-nn)
    quad = ElemQuadrature(kernel === :dt ? Laplace3D_FxdU() : kernel === :d ? Laplace3D_DxU() : Laplace3D_FxU())
    try
        # the single layer at a node of a proxy element: no self row (checked before any row)
        if kernel === :sl
            for t in 1:m, o in owners[t]
                hit = get(elem, o.panel, nothing)
                (hit === nothing || groups[hit[1]].direct[hit[2]]) && continue
                throw(ArgumentError("$what: target $t lies on node $(o.node) of panel $(o.panel), a proxy element (its " *
                                    "node count is not an SCTL order): SCTL has no self row there"))
            end
        end
        m == 0 && return tsl, blks
        for g in groups
            zrows = [Int[] for _ in g.ids]                  # (Dᵀ, D: the certified in-plane targets with node terms)
            if kernel === :sl
                nl = _gl_near_list(g, X)
                Xa, _, nla = _gl_elem_targets(g, nl, X, nothing, owners)
                blocks = near_blocks(quad, g.elist, nla, Xa; tol)
                sign_row = (e, t) -> 1.0
            else
                # flat panels: the targets certified in the panel's plane (see the docstring) get no SCTL row (its
                # off-node rule there is a one-sided limit): none where the node-rule term is zero too, else (zrows)
                # a row of zeros minus the node rule, added after SCTL's blocks
                plane = map(g.ids) do k
                    P = ps[k]
                    P isa Union{FlatPanel, DielectricBIE.TensorPanel} && return (P.normal, P.points[1], k)
                    P isa DielectricBIE.CurvedPanel{<:DielectricBIE._BilinearMap} &&           # (flat: a polyhedron's)
                        return (P.normals[1], P.points[1], k)
                    return nothing
                end
                nl = _gl_near_list(g, X, (e, t) -> begin
                    plane[e] === nothing && return true
                    pn, y1, k = plane[e]
                    if !owns(t, k)
                        x1, x2, x3 = X[1, t], X[2, t], X[3, t]
                        abs(pn[1] * (x1 - y1[1]) + pn[2] * (x2 - y1[2]) + pn[3] * (x3 - y1[3])) <= hb || return true
                        kernel === :dt && abs(pn[1] * Nrm[1, t] + pn[2] * Nrm[2, t] + pn[3] * Nrm[3, t]) < 1 - 1e-12 &&
                            return true
                    end
                    _node_rule_zero(ps[k], t, X, Nrm, kernel, policy) || push!(zrows[e], t)
                    return false
                end)
                Xa, Na, nla = _gl_elem_targets(g, nl, X, kernel === :dt ? Nrm : nothing, owners)
                blocks = kernel === :dt ? near_blocks(quad, g.elist, nla, Xa; normals = Na, tol) :
                                          near_blocks(quad, g.elist, nla, Xa; tol)
                # SCTL's rows are -Dᵀ (Laplace3D_FxdU dotted with the target normal) and -D with the element's normal
                # as source normal; a self row (a panel's own node) is dotted with the element's normal too
                sign_row = kernel === :d ? (e, t) -> -g.sgn[e] :
                           (e, t) -> g.direct[e] && owns(t, g.ids[e]) ? -g.sgn[e] : -1.0
            end
            sub! = (e, ts, A) -> (P = ps[g.ids[e]];
                                  DielectricBIE._sub_node_rule!(A, P.points, P.weights, ts, X, Nrm, kernel, policy;
                                                                normals = kernel === :d ? [_gl_normal(P, j) for j in 1:num_points(P)] : nothing))
            for (e, (ts, A)) in enumerate(_gl_blocks(g, nl, blocks, sign_row, sub!))
                if !isempty(zrows[e])
                    zt = zrows[e]
                    p = sortperm([ts; zt])
                    ts = [ts; zt][p]; A = [A; sub!(e, zt, zeros(length(zt), size(A, 2)))][p, :]
                end
                tsl[g.ids[e]] = ts; blks[g.ids[e]] = A
            end
        end
    finally
        close(quad)
        foreach(g -> close(g.elist), groups)
    end
    return tsl, blks
end

# whether target t's node-rule terms over the nodes of panel P (_sub_node_rule!'s, under the policy) are all zero
function _node_rule_zero(P, t::Int, X::Matrix{Float64}, Nrm, kernel::Symbol, policy)
    B = zeros(1, num_points(P))
    DielectricBIE._sub_node_rule!(B, P.points, P.weights, [t], X, Nrm, kernel, policy;
                                  normals = kernel === :d ? [_gl_normal(P, j) for j in 1:num_points(P)] : nothing)
    return all(iszero, B)
end

# SCTL's targets of a group (its near list nl over the targets X, the common coordinates; their normals Nrm for Dᵀ): X,
# and for each (element, near target) pair whose target lies on a node of the element, the element being the panel
# itself, one more column with that element's own node (its first owner on the panel: the lowest node index at the
# coordinate), so that each element gets its own copy of a shared coordinate and its Duffy self row. Returns the
# columns, their normals and the near list over them, in nl's order per element (SCTL's blocks follow it)
function _gl_elem_targets(g, nl, X::Matrix{Float64}, Nrm, owners)
    m = size(X, 2); p2 = g.order^2
    trg = copy(nl.trg); extra = Int[]; xe = Float64[]
    for e in eachindex(g.ids)
        g.direct[e] || continue
        k = g.ids[e]
        for i in nl.ptr[e]:nl.ptr[e + 1] - 1
            t = nl.trg[i]
            j = findfirst(o -> o.panel == k, owners[t])
            j === nothing && continue
            push!(extra, t); append!(xe, view(g.X, :, (e - 1) * p2 + owners[t][j].node))
            trg[i] = m + length(extra)
        end
    end
    isempty(extra) && return X, Nrm, nl
    return hcat(X, reshape(xe, 3, :)), Nrm === nothing ? nothing : hcat(Nrm, Nrm[:, extra]),
           NearList(nl.ptr, trg, m + length(extra))
end

# the near-correction APIs over _sctl_gl_blocks: every entry of the blocks in one CSC matrix (the one writer), the node
# rule's coincident pairs skipped (rcut = 0), as always
function DielectricBIE.sctl_gl_corrections(interface::DielectricInterface, sources::AbstractVector{<:Integer};
                                           tol::Real, kernel::Symbol = :DT)
    kernel in (:DT, :D) || throw(ArgumentError("sctl_gl_corrections: kernel must be :DT or :D, got :$kernel"))
    X, Nrm = DielectricBIE._node_coords(interface)
    n = size(X, 2)
    tsl, blocks = DielectricBIE._sctl_gl_blocks(interface, sources, kernel === :DT ? :dt : :d, X, Nrm,
                                                DielectricBIE._node_owners(interface); tol,
                                                policy = DielectricBIE._NodeRulePolicy(0.0))
    return DielectricBIE._blocks_to_csc(n, n, tsl, DielectricBIE.panel_column_ranges(interface), blocks; keep_zeros = true)
end

function DielectricBIE.sctl_gl_potential_corrections(interface::DielectricInterface, sources::AbstractVector{<:Integer},
                                                     targets::AbstractMatrix; tol::Real)
    size(targets, 1) == 3 || throw(DimensionMismatch("targets must be 3 × Nt"))
    ps = interface.panels
    n = num_points(interface)
    X = Matrix{Float64}(targets)
    nt = size(X, 2)
    # a target within the snap radius of a node of a source panel (max(1e-13 × its size, 2^-48 × the extent of the
    # nodes): _snap_targets, the potentials' snapping) lies on it, its owners every source node at that node's
    # coordinate: SCTL's self rows of their elements, or an error on a proxy element. The target is not moved: the node
    # rule is formed at the caller's coordinate, where the caller's far sum is
    _, owners = DielectricBIE._snap_targets(ps, :all, X; eligible = sources)
    tsl, blocks = DielectricBIE._sctl_gl_blocks(interface, sources, :sl, X, nothing, owners; tol,
                                                policy = DielectricBIE._NodeRulePolicy(0.0))
    return DielectricBIE._blocks_to_csc(nt, n, tsl, DielectricBIE.panel_column_ranges(interface), blocks; keep_zeros = true)
end

DielectricBIE.node_rule_policy(::SCTLDTFar) = DielectricBIE._NodeRulePolicy(0.0)

# ---- the surface corrections of cut densities: double and single layers of smooth densities, SCTL elements ----

# Gauss-Legendre elements on the rectangles (normal +e_k: the parametrization's d/du x d/dv), the nodes, normals and
# weights of their node rule, and SCTL's near corrections (accurate minus node rule) of the double layer (source
# normal) and the single layer at the targets
function DielectricBIE.gcq_surface_corrections(rects, targets::AbstractMatrix; order::Int = 8, tol::Real = 1e-10)
    # tangent pairs with t1 x t2 = +e_k
    tg(k) = k == 1 ? (2, 3) : k == 2 ? (3, 1) : (1, 2)
    el = QuadElemList(order, length(rects)) do e, u, v
        k, c, lo, hi, _ = rects[e]
        t1, t2 = DielectricBIE._surf_tang(k)                 # lo, hi are given in increasing axis order
        a1, a2 = tg(k)
        x = zeros(3); x[k] = c
        val = Dict(t1 => (lo[1], hi[1]), t2 => (lo[2], hi[2]))
        x[a1] = val[a1][1] + u * (val[a1][2] - val[a1][1]); x[a2] = val[a2][1] + v * (val[a2][2] - val[a2][1])
        x
    end
    ff = far_field_nodes(el; tol = tol)
    Y = Matrix{Float64}(targets)
    CD, _ = near_correction(Laplace3D_DxU(), el; targets = Y, tol = tol)
    CS, _ = near_correction(Laplace3D_FxU(), el; targets = Y, tol = tol)
    coef = repeat([r[5] for r in rects], inner = order^2)
    return DielectricBIE.GCQSurface(Matrix{Float64}(ff.X), Matrix{Float64}(ff.normal), Vector{Float64}(ff.weights), coef,
                                    sparse(CD), sparse(CS))
end

# ---- off-surface potential: SCTL's BoundaryIntegralOp for the single layer, targets set ----

function DielectricBIE.potential_operator(ev::DielectricBIE.SCTLPotential, interface::DielectricInterface,
                                          targets::AbstractMatrix)
    op, Pm, Xt = _sctl_potential_op(ev, interface, targets)
    nt = size(Xt, 2)
    apply = σ -> nt == 0 ? Float64[] : compute_potential(op, Pm * σ)
    # one application at a time: SCTL's operator keeps its state across applications (DielectricBIE._serial_map)
    return DielectricBIE._serial_map(apply, nt, size(Pm, 2))
end

# SCTLPotential's operator (its element lists added, its targets set and set up), the map Pm of the density from the
# interface's nodes to SCTL's element nodes, and the target coordinates Xt: the very array passed to set_target_coord!
# (a test observes it)
function _sctl_potential_op(ev::DielectricBIE.SCTLPotential, interface::DielectricInterface, targets::AbstractMatrix)
    size(targets, 1) == 3 || throw(DimensionMismatch("targets must be 3 × Nt"))
    ps = interface.panels
    all(is_gl_panel, ps) ||
        throw(ArgumentError("SCTLPotential needs Gauss-Legendre × Gauss-Legendre panels (is_gl_panel: FlatPanels, " *
                            "GL TensorPanels and CurvedPanels); GCQ edge and corner panels are not"))
    # one SCTL element list per proxy order: the smallest order at least the panel's nodes per direction. The density
    # is interpolated from the panel's nodes to the proxy's (exact for its polynomial), so any n_quad works.
    offs = cumsum([0; [num_points(P) for P in ps]])
    params = [_panel_param(P) for P in ps]
    nper = [max(length(xu), length(xv)) for (_, xu, xv) in params]
    pord = map(nper) do q
        i = findfirst(>=(q), _SCTL_ORDERS)
        i === nothing && throw(ArgumentError("SCTLPotential: panels with $q nodes per direction exceed SCTL's orders"))
        _SCTL_ORDERS[i]
    end
    op = BoundaryIntegralOp(Laplace3D_FxU(); accuracy = ev.tol / 10.0^_EXTRA_DIGITS)
    I = Int[]; J = Int[]; V = Float64[]
    row = 0
    # the panels that are their own element (p nodes per direction), with the element's node coordinates
    own = Dict{Int, Matrix{Float64}}()
    for p in sort!(unique(pord))
        ids = findall(==(p), pord)
        el = QuadElemList(p, length(ids)) do e, u, v
            params[ids[e]][1](u, v)
        end
        Xe = first(node_coord(el))
        for (e, k) in enumerate(ids)
            _, xu, xv = params[k]
            length(xu) == length(xv) == p || continue
            Xk = Xe[:, (e - 1) * p^2 + 1:e * p^2]
            maximum(t -> norm(Xk[:, t] .- collect(ps[k].points[t])), 1:p^2) <= 1e-13 * _gl_diam(ps[k]) && (own[k] = Xk)
        end
        xn = param_nodes(p)
        for k in ids
            _, xu, xv = params[k]
            M = kron(lagrange_interp_matrix(xu, xn), lagrange_interp_matrix(xv, xn))   # p^2 × (panel nodes)
            for c in axes(M, 2), r in axes(M, 1)
                v = M[r, c]
                abs(v) > 1e-15 || continue                  # identity rows when the nodes coincide
                push!(I, row + r); push!(J, offs[k] + c); push!(V, v)
            end
            row += p^2
        end
        add_elem_list!(op, el, "q" * lpad(p, 2, '0'))
    end
    Pm = sparse(I, J, V, row, offs[end])                    # interface nodes -> SCTL proxy nodes
    nt = size(targets, 2)
    Xt = _sctl_potential_targets(ps, own, targets)
    nt == 0 || set_target_coord!(op, Xt)
    nt == 0 || setup!(op)
    return op, Pm, Xt
end

# SCTLPotential's targets (3 × Nt) for its monolithic evaluator. SCTL matches a target to an element node by exact
# equality (then the Duffy self row): a target on a node of a panel that is its own element (`own`: panel => the
# element's node coordinates), or within max(1e-13 × its size, 2^-48 × the nodes' extent) of one, is snapped onto it
# (DielectricBIE._snap_targets, the own elements eligible) and given the element's node (its first owner's
# element-local copy), which the panel's stored node equals only to rounding; off it SCTL's near rule leaves the node
# rule's 1/r uncancelled (0.5 off). A proxy's nodes are not the panel's: its targets stay, and SCTL's off-node rule is
# accurate there (the single layer is continuous).
function _sctl_potential_targets(ps, own::Dict{Int, Matrix{Float64}}, targets::AbstractMatrix)
    Xs, owners = DielectricBIE._snap_targets(ps, :all, targets; eligible = sort!(collect(keys(own))),
                                             node = (k, j) -> view(own[k], :, j))
    return DielectricBIE._owner_elem_coords(Xs, owners)
end

# point charges -> targets (volume sources: right-hand sides, the far part of PrecomputedVolumeField)
function DielectricBIE.point_charge_field(far::SCTLFarField, sources::AbstractMatrix, charges::AbstractVector,
                                          targets::AbstractMatrix; grad::Bool = false, hess::Bool = false)
    (grad && hess) && throw(ArgumentError("ask for the gradient or the Hessian"))
    size(targets, 2) == 0 && return hess ? zeros(6, 0) : grad ? zeros(3, 0) : zeros(0)
    if hess                                    # Laplace3D_Fxd2U: row-major 3x3 per target -> xx, yy, zz, xy, xz, yz
        d = clamp(ceil(Int, -log10(far.tol)) + 5, 1, 15)
        U = fmm_eval(Laplace3D_Fxd2U(), Matrix{Float64}(sources), Vector{Float64}(charges), Matrix{Float64}(targets); digits = d)
        return U[[1, 5, 9, 2, 3, 6], :]
    end
    # PVFMM needs about 5 digits more than requested for a max error (relative to the largest value) below tol on
    # point charges, measured with 1e5 random points: gradients at digits 10 -> 2.5e-6, 12 -> 1.5e-8, 15 -> 7.8e-11;
    # potentials at 12 -> 4e-10 to 3.5e-9, 15 -> 8e-13
    d = clamp(ceil(Int, -log10(far.tol)) + 5, 1, 15)
    U = fmm_eval(grad ? Laplace3D_FxdU() : Laplace3D_FxU(), Matrix{Float64}(sources), Vector{Float64}(charges),
                 Matrix{Float64}(targets); digits = d)
    return grad ? U : vec(U)
end

# single- and double-layer potentials of nd densities on the same sources (layer_field): Laplace3D_FxU for the charges,
# Laplace3D_DxU (source normals) for the dipoles, one tree per kernel, nd evaluations on it
function DielectricBIE.layer_field(far::SCTLFarField, sources::AbstractMatrix, normals::AbstractMatrix,
                                   charges::AbstractMatrix, dipoles::AbstractMatrix, targets::AbstractMatrix)
    nd = size(charges, 1)
    size(targets, 2) == 0 && return zeros(nd, 0)
    d = clamp(ceil(Int, -log10(far.tol)) + 5, 1, 15)
    Xs = Matrix{Float64}(sources); Xn = Matrix{Float64}(normals); Xt = Matrix{Float64}(targets)
    U = zeros(nd, size(Xt, 2))
    for f in 1:nd
        U[f, :] .= vec(fmm_eval(Laplace3D_FxU(), Xs, Vector{Float64}(charges[f, :]), Xt; digits = d)) .+
                   vec(fmm_eval(Laplace3D_DxU(), Xs, Xn, Matrix{Float64}(reshape(dipoles[f, :], 1, :)), Xt; digits = d))
    end
    return U
end

# node-rule single-layer potential, nodes -> targets, by ParticleFMM (for GCQPotential(far = SCTLFarField()))
function DielectricBIE._pottrg_far(far::SCTLFarField, interface::DielectricInterface, targets::AbstractMatrix)
    X, _ = _interface_targets_normals(interface)
    w = Vector{Float64}(all_weights(interface))
    nt = size(targets, 2); n = length(w)
    fmm = ParticleFMM(Laplace3D_FxU(); digits = _digits(far.tol))
    set_sources!(fmm, X); set_targets!(fmm, Matrix{Float64}(targets))
    F = Matrix{Float64}(undef, 1, n); U = Matrix{Float64}(undef, 1, nt)
    return DielectricBIE.LinearMap{Float64}(nt, n) do σ
        F[1, :] .= w .* σ
        set_density!(fmm, F)
        vec(copy(fmm_evaluate!(U, fmm)))
    end
end

function DielectricBIE.sctl_near_list(interface::DielectricInterface; tol::Real = 1e-10, radius = nothing,
                                      targets = nothing)
    X, _ = _interface_targets_normals(interface)
    n = size(X, 2)
    r = if radius === nothing
        rr = Vector{Float64}(undef, n)
        for g in _sctl_groups(interface, "sctl_near_list (without `radius`)")
            rr[g.perm] .= far_field_nodes(g.elist; tol = tol).radius
        end
        rr
    elseif radius isa Real
        fill(Float64(radius), n)
    else
        length(radius) == n || throw(DimensionMismatch("need one radius per node ($n), got $(length(radius))"))
        Vector{Float64}(radius)
    end
    return near_list(X, r, [num_points(p) for p in interface.panels], targets === nothing ? X : targets)
end

function apply_far!(Y::AbstractMatrix, f::SCTLDTOp, X::AbstractMatrix)
    for k in axes(X, 2)
        @inbounds for (s, d) in enumerate(f.perm)
            f.x[s] = X[d, k]
        end
        compute_potential!(f.y, f.op, f.x)
        @inbounds for (s, d) in enumerate(f.perm)
            Y[d, k] = -f.y[s]
        end
    end
    return Y
end

# ---- precompile workload (see src/precompile.jl): the SCTL backends on small problems ----
# libsctljl needs AVX-512 (Illegal instruction otherwise): on other CPUs nothing is run at precompile time
using PrecompileTools: @setup_workload, @compile_workload
_avx512() = Sys.islinux() && occursin("avx512f", read("/proc/cpuinfo", String))
@setup_workload begin
    if _avx512()
        @compile_workload begin
            src = PointSource((0.1, 0.15, 0.2), 1.0)
            T = [0.0 0.3 2.0; 0.0 0.2 0.0; 0.55 0.0 0.0]
            # FlatPanel box: the default near correction (sctl_gl_corrections) with FMM3D, the whole D^T by SCTL,
            # the off-surface potential
            itf = DielectricBIE.single_dielectric_box3d(1.0, 1.0, 1.0, 4, 0.5, 4.0, 1.0, Float64)
            b = rhs_dielectric_box3d(itf, src, 4.0)
            σ = dielectric_operator(itf; far = FMM3DFarField(1e-6)) * b
            dielectric_operator(itf; far = SCTLFarField(tol = 1e-6), near = SCTLNearQuad()) * b
            potential_operator(SCTLPotential(tol = 1e-6), itf, T) * σ
            # GCQ box: FMM3D's and SCTL's far field (the default with SCTL loaded), the GCQ potential, the
            # point-charge field
            gi = single_dielectric_box3d_gcq(1.0, 1.0, 1.0, 10.0, 1.0; nlev = 0, n_quad = 3,
                                             rule = edge_gcq_rule(10.0, 1.0; tol = 1e-3))
            bi = rhs_dielectric_box3d(gi, src, 10.0)
            σi, _ = solve_dielectric_box3d_gcq(dielectric_operator(gi; far = FMM3DFarField(1e-6)), bi, gi; rtol = 1e-6)
            potential_operator(GCQPotential(far = FMM3DFarField(1e-6)), gi, T) * σi
            solve_dielectric_box3d_gcq(dielectric_operator(gi), bi, gi; rtol = 1e-6)
            point_charge_field(SCTLFarField(), rand(3, 20), rand(20), rand(3, 5))
            # curved sphere with GCQ edge panels: GCQNearQuad (the GCQ rows in Julia, SCTL's for the GL panels)
            m = DielectricBIE._precompile_sphere_mesh()
            solve_dielectric_box3d_gcq(dielectric_operator(m.interface; near = GCQNearQuad(quad_tol = 1e-6)),
                                       rhs_dielectric_box3d(m.interface, PointSource((0.0, 0.0, 2.0), 1.0), 1.0),
                                       m.interface; rtol = 1e-6)
            # the campaign with either far field
            for far in (:fmm3d, :sctl)
                mktempdir() do dir
                    DielectricBIE._precompile_four_index(DielectricBIE._precompile_campaign(dir), far)
                end
            end
        end
    end
end

end # module
