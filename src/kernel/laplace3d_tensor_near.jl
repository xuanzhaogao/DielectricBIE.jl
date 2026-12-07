# Product integration on `TensorPanel`s: tensor_near_row, the row of a target near a panel in the panel's node basis,
# which the curved engine (gcq_curved_near.jl) and the TensorPanel potentials (potential_tensor, GCQPotential) use;
# tensor_isfar, the complement of the near predicate gcq_near (solver/product_near.jl); laplace3d_DT_tensor_corrections,
# the raw FMM3D pairing's Dᵀ correction, an adapter over the one near builder (solver/near_blocks.jl); the snapping of
# potential targets onto GL nodes, and potential_tensor.
#
# For a target near a source panel, the exact row
#     ∫_panel K(x - y) σ(y) dA(y),   σ in the panel's tensor interpolation space,
# is computed by product integration: every (fine u-segment, fine v-segment)
# pair is subdivided (quadtree) until each leaf is farther than η·(its size)
# from the target, and leaves use the segments' own nodes or 12-point
# Gauss-Legendre (Gauss-Jacobi for the weight x^pw on a leaf touching an edge)
# with the segments' Lagrange bases. The single-layer corrections of Gauss-Legendre × Gauss-Legendre source panels in
# potential_tensor are SCTL's (sctl_gl_potential_corrections); the product integration serves the GCQ edge and corner
# panels.

# points (as offsets from c), weights (with x^pw and length L) and basis for the leaf
# [c + a, c + b] ⊂ segment k. Leaves are carried as offsets from the target's
# projection c onto the panel, so that leaves far smaller than the floating-point
# spacing at c (a target within ~1e-17 of an edge, at an O(1) position along it)
# still have distinct nodes; absolute positions are used only for the basis and the
# weight x^pw, where rounding is harmless.
function _tensor_leaf_rule(r::TensorRule1D, L, k, c, a, b)
    sa, sb = r.segs[k]
    wt(u) = r.pw == 0 ? 1.0 : u^r.pw
    if a == sa - c && b == sb - c && length(r.z0) >= TENSOR_NEAR_M
        return r.fx[:, k] .- c, L .* r.fw[:, k], nothing
    elseif r.pw != 0 && a == -c
        zj, wj = _tensor_gj(r.pw)
        off = a .+ (b - a) .* (1 .+ zj) ./ 2              # = c + off ∈ [0, c + b]
        wts = ((c + b) / 2)^(r.pw + 1) .* wj .* L
    else
        zm, wm = TENSOR_NEAR_GL
        off = a .+ (b - a) .* (1 .+ zm) ./ 2
        wts = (b - a) / 2 .* wm .* L .* wt.(c .+ off)
    end
    return off, wts, _tensor_lagrange_mat(r.z0, r.bw, 2 .* ((c .+ off) .- sa) ./ (sb - sa) .- 1)
end

# distance from the target to the leaf [cu+ua, cu+ub] × [cv+va, cv+vb]; (tu, tv) are the
# target's offsets from (cu, cv) (zero when it projects inside the panel), h its height
_tensor_leaf_dist(p::TensorPanel, tu, tv, h, ua, ub, va, vb) =
    sqrt(((tu - clamp(tu, ua, ub)) * p.Lu)^2 + ((tv - clamp(tv, va, vb)) * p.Lv)^2 + h^2)

# The product integration of tensor_near_row on the fine grid: every (fine u-segment, fine v-segment) pair on its own,
# accumulated at the fine nodes and projected with P at the end. The reference for tensor_near_row.
function _tensor_near_row_fine(kern::F, p::TensorPanel, xl; η = 1.5, maxdepth = 120) where F
    ru, rv = p.ru, p.rv
    nzu, nzv = length(ru.z0), length(rv.z0)
    rowfine = zeros(length(ru.segs) * nzu, length(rv.segs) * nzv)
    direct = nzu >= TENSOR_NEAR_M && nzv >= TENSOR_NEAR_M
    r0 = xl .- p.o
    ut = dot(r0, p.eu) / p.Lu; vt = dot(r0, p.ev) / p.Lv; h = dot(r0, p.normal)
    cu = clamp(ut, 0.0, 1.0); cv = clamp(vt, 0.0, 1.0)
    tu = ut - cu; tv = vt - cv
    # x - y for y at offsets (ou, ov) from (cu, cv)
    sep(ou, ov) = ((tu - ou) * p.Lu) .* p.eu .+ ((tv - ov) * p.Lv) .* p.ev .+ h .* p.normal
    stack = NTuple{5, Float64}[]
    for (ku, (sau, sbu)) in enumerate(ru.segs), (kv, (sav, sbv)) in enumerate(rv.segs)
        iu = (ku - 1) * nzu .+ (1:nzu); iv = (kv - 1) * nzv .+ (1:nzv)
        a0u, b0u, a0v, b0v = sau - cu, sbu - cu, sav - cv, sbv - cv
        if direct && _tensor_leaf_dist(p, tu, tv, h, a0u, b0u, a0v, b0v) >
                     η * max((sbu - sau) * p.Lu, (sbv - sav) * p.Lv)
            @inbounds for b in 1:nzv, a in 1:nzu
                rowfine[iu[a], iv[b]] += kern(sep(ru.fx[a, ku] - cu, rv.fx[b, kv] - cv)) *
                                         (p.Lu * ru.fw[a, ku]) * (p.Lv * rv.fw[b, kv])
            end
            continue
        end
        empty!(stack); push!(stack, (a0u, b0u, a0v, b0v, 0.0))
        while !isempty(stack)
            ua, ub, va, vb, depth = pop!(stack)
            du = (ub - ua) * p.Lu; dv = (vb - va) * p.Lv
            d = _tensor_leaf_dist(p, tu, tv, h, ua, ub, va, vb)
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
            pu, wu, Bu = _tensor_leaf_rule(ru, p.Lu, ku, cu, ua, ub)
            pv, wv, Bv = _tensor_leaf_rule(rv, p.Lv, kv, cv, va, vb)
            K = [kern(sep(pu[a], pv[b])) * wu[a] * wv[b] for a in eachindex(pu), b in eachindex(pv)]
            C = Bu === nothing ? K : Bu * K
            C = Bv === nothing ? C : C * Bv'
            @views rowfine[iu, iv] .+= C
        end
    end
    M = ru.P' * rowfine * rv.P
    return vec(permutedims(M))
end

"""
    tensor_near_row(kern, p, xl; η=1.5, maxdepth=120)

Row r with Σ_k r_k σ_k ≈ ∫_p kern(x - y) σ(y) dA(y) for σ in the panel's tensor
interpolation space; `xl` is the target in p's anchor frame (x - p.anchor).

Product integration on a quadtree over the panel, subdivided until each leaf is
farther than η·(its size) from the target. In a GCQ direction the root is the
cluster of all fine segments, which splits into the cluster one segment shorter and
its last segment, so that the dyadic segments near the edge stay one leaf while the
target is far from them. Leaves use the clusters' moment rules, the segments' own
nodes, or 12-point Gauss-Legendre (Gauss-Jacobi on a leaf touching the edge) with
the segments' Lagrange bases, and add directly into the panel's node basis.
"""
# buffers of tensor_near_row for rules with up to nz fine nodes per segment and nb basis functions
struct _TensorRowWS
    M::Matrix{Float64}
    K::Matrix{Float64}
    T::Matrix{Float64}
    u::Tuple{Vector{Float64}, Vector{Float64}, Matrix{Float64}, Matrix{Float64}}
    v::Tuple{Vector{Float64}, Vector{Float64}, Matrix{Float64}, Matrix{Float64}}
    stack::Vector{Tuple{Int, Float64, Float64, Int, Float64, Float64, Int}}
end

function _TensorRowWS(nz::Int, nb::Int)
    q = max(TENSOR_NEAR_M, TENSOR_NEAR_Q, nz)
    dir() = (zeros(TENSOR_NEAR_M), zeros(TENSOR_NEAR_M), zeros(nz, TENSOR_NEAR_M), zeros(nb, TENSOR_NEAR_M))
    return _TensorRowWS(zeros(nb, nb), zeros(q, q), zeros(nb, q), dir(), dir(), Tuple{Int, Float64, Float64, Int, Float64, Float64, Int}[])
end

# a workspace for every panel of `panels`
_TensorRowWS(panels::AbstractVector{<:TensorPanel}) =
    _TensorRowWS(maximum(p -> max(length(p.ru.z0), length(p.rv.z0)), panels),
                 maximum(p -> max(size(p.ru.P, 2), size(p.rv.P, 2)), panels))

function tensor_near_row(kern::F, p::TensorPanel, xl; η = 1.5, maxdepth = 120, ws::_TensorRowWS = _TensorRowWS([p])) where F
    ru, rv = p.ru, p.rv
    tu_, tv_ = _tensor_near_tables(ru), _tensor_near_tables(rv)
    (isempty(tu_.clu) && length(ru.segs) > 1 || isempty(tv_.clu) && length(rv.segs) > 1) &&
        return _tensor_near_row_fine(kern, p, xl; η, maxdepth)
    r0 = xl .- p.o
    ut = dot(r0, p.eu) / p.Lu; vt = dot(r0, p.ev) / p.Lv; h = dot(r0, p.normal)
    cu = clamp(ut, 0.0, 1.0); cv = clamp(vt, 0.0, 1.0)
    tu = ut - cu; tv = vt - cv
    sep(ou, ov) = ((tu - ou) * p.Lu) .* p.eu .+ ((tv - ov) * p.Lv) .* p.ev .+ h .* p.normal
    nbu, nbv = size(ru.P, 2), size(rv.P, 2)
    M = view(ws.M, 1:nbu, 1:nbv); fill!(M, 0.0)
    Kb = ws.K; Tb = view(ws.T, 1:nbu, :); wsu = ws.u; wsv = ws.v
    root(r, tb, c) = isempty(tb.clu) ? (1, -c, 1 - c) : (-length(r.segs), -c, 1 - c)
    ku0, a0u, b0u = root(ru, tu_, cu); kv0, a0v, b0v = root(rv, tv_, cv)
    stack = ws.stack; empty!(stack); push!(stack, (ku0, a0u, b0u, kv0, a0v, b0v, 0))
    while !isempty(stack)
        ku, ua, ub, kv, va, vb, depth = pop!(stack)
        du = (ub - ua) * p.Lu; dv = (vb - va) * p.Lv
        d = _tensor_leaf_dist(p, tu, tv, h, ua, ub, va, vb)
        if d <= η * max(du, dv) && depth < maxdepth
            su = du > dv / 2 && η * du >= d
            sv = dv > du / 2 && η * dv >= d
            !su && !sv && (du >= dv ? (su = true) : (sv = true))
            us = su ? _tensor_dir_split(ru, ku, cu, ua, ub) : ((ku, ua, ub),)
            vs = sv ? _tensor_dir_split(rv, kv, cv, va, vb) : ((kv, va, vb),)
            for (k1, a1, b1) in us, (k2, a2, b2) in vs
                push!(stack, (k1, a1, b1, k2, a2, b2, depth + 1))
            end
            continue
        end
        pu, shu, Gu, fu = _tensor_leaf_map!(wsu, ru, tu_, p.Lu, ku, cu, ua, ub)
        pv, shv, Gv, fv = _tensor_leaf_map!(wsv, rv, tv_, p.Lv, kv, cv, va, vb)
        nu, nv = length(pu), length(pv)
        K = view(Kb, 1:nu, 1:nv); T1 = view(Tb, :, 1:nv)
        @inbounds for b in 1:nv, a in 1:nu
            K[a, b] = kern(sep(pu[a] - shu, pv[b] - shv))
        end
        mul!(T1, Gu, K)
        mul!(M, T1, Gv', fu * fv, true)
    end
    return vec(permutedims(M))
end

"""
    tensor_isfar(p, xl; quad_tol=1e-12, η_gcq=2.0, gcq_far=:max)

Whether the panel's own rule may be used for target `xl` (in p's anchor frame): the complement of the near predicate,
`!DielectricBIE.gcq_near(p, xl; quad_tol, η_gcq, gcq_far)[1]` (its rule there; computed by its flag alone,
`_gcq_isnear`), with these defaults. Module-qualified, not exported.
"""
tensor_isfar(p::TensorPanel, xl; quad_tol = 1e-12, η_gcq = 2.0, gcq_far::Symbol = :max) =
    !_gcq_isnear(p, xl; quad_tol, η_gcq, gcq_far)

# ∂_{n_x} G(x,y) for d = x - y, G = 1/(4π|d|)  (the negative of laplace3d_grad(y, x, n)): the Dᵀ kernel of a
# tensor_near_row (the tests' references; the study harness's staged copy of the deleted box builder)
_tensor_dnG(nx, d) = -(nx[1] * d[1] + nx[2] * d[2] + nx[3] * d[3]) / (4π * sqrt(d[1]^2 + d[2]^2 + d[3]^2)^3)

"""
    laplace3d_DT_tensor_corrections(interface; reuse=true, quad_tol=1e-12, η_gcq=2.0, gcq_far=:max, sources=nothing)

Sparse correction C such that `laplace3d_DT_fmm3d(interface, tol) + C` is the near-corrected D^T operator in
DielectricBIE's sign convention (entries laplace3d_grad(y_j, x_i, n_i) w_j): the one near builder's correction,
`near_corrections(GCQNearQuad(; quad_tol, η_gcq, gcq_far, reuse), interface, sources)` (every block entry stored;
SCTL's for the Gauss-Legendre × Gauss-Legendre source panels, so an interface with such panels needs `using SCTL`),
under the raw FMM3D pairing's legacy cutoff whatever `default_far_field()` is: the node-rule term of a pair closer than
2^-54 × box (box the largest coordinate extent of the nodes) is left out, as `laplace3d_DT_fmm3d` (FMM3D, which skips
below ~2^-51 × its box) leaves it out; the pairs in the band [2^-54, 2^-48] × box, which FMM3D may or may not skip, keep
it, and their count is a warning. A build that makes its far operator and its correction together settles the band
(`dielectric_operator`, `lhs_dielectric_box3d_gcq_fmm3d`: the matched FMM3D operator). With `sources` (panel indices)
only the columns of those source panels are computed, the others are zero. Returns (C, stats),
`stats = (pairs, unique)`: the near pairs of the GCQ source panels and the rows computed for them (fewer with `reuse`).
"""
function laplace3d_DT_tensor_corrections(interface::DielectricInterface{TensorPanel{T}, T};
                                         reuse::Bool = true, quad_tol = 1e-12, η_gcq = 2.0,
                                         gcq_far::Symbol = :max, sources = nothing) where T
    q = GCQNearQuad(; reuse, quad_tol, η_gcq, gcq_far)
    X, Nrm = _node_coords(interface)
    n = size(X, 2); cols = panel_column_ranges(interface)
    policy = _NodeRulePolicy(_fmm3d_rcut(X))
    tsl, blocks, st = _near_panel_blocks(interface, :dt, X, Nrm, _node_owners(interface); q, policy,
                                         sources = sources === nothing ? eachindex(interface.panels) : collect(sources))
    nband = _band_pairs(tsl, cols, X, policy, 2.0^-48 * _coord_box(X))
    nband > 0 && @warn "$nband near pairs closer than 2^-48 × box size: FMM3D may or may not skip them"
    return _blocks_to_csc(n, n, tsl, cols, blocks; keep_zeros = true), (pairs = st.eligible, unique = st.computed)
end

# The near pairs (target t of tsl[k], node j of panel k: cols[k]) closer than `band` whose node-rule term the policy (a
# _NodeRulePolicy, solver/backends.jl) keeps: those FMM3D may or may not skip. Only node pairs within `band` can be such,
# so they are found by a KD search within 2 band (a superset whatever rounding the tree's distances carry), decided on r²
function _band_pairs(tsl::Vector{Vector{Int}}, cols::Vector{UnitRange{Int}}, X::Matrix{Float64}, policy, band::Float64)
    panel = zeros(Int, size(X, 2))
    for (k, c) in enumerate(cols), j in c
        panel[j] = k
    end
    cnt = 0
    for (t, nb) in enumerate(inrange(KDTree(X), X, 2 * band)), j in nb
        r2 = (X[1, t] - X[1, j])^2 + (X[2, t] - X[2, j])^2 + (X[3, t] - X[3, j])^2
        (_skip_pair(r2, policy.rcut2) || r2 >= band^2) && continue
        insorted(t, tsl[panel[j]]) && (cnt += 1)
    end
    return cnt
end

# The targets (3 × Nt) with every target within max(1e-13 × (node diameter), 2^-48 × box) of a node of a GL×GL panel
# `gl` moved onto that node (its `points` entry: SCTL's node coordinates when the panel is its own SCTL element); box is
# the largest coordinate extent of all interface nodes and the targets. The node rule of the single layer is skipped at
# r = 0 by the direct sums, below ~2^-51 × box by FMM3D, and at r² = 0 by the subtraction in
# sctl_gl_potential_corrections: a target a rounding error off a node would keep an uncancelled ~1/r term in one of
# them (2^-48 × box covers FMM3D's band on panels smaller than ~4e-3 × box). On the node all of them skip it, and
# SCTL's correction is the Duffy self row. `node(k, j)`: the coordinates that node j of panel k is moved to
# (SCTLPotential passes its SCTL elements' node coordinates). `hit` (a vector of (k, j), one per target), when given,
# records the node each target was moved onto; `hbox`, when given, is _snap_hbox(panels, targets), computed by the
# caller. GCQPotential passes all panels as `gl`, GL and GCQ.
function _snap_to_gl_nodes(panels, gl, targets::AbstractMatrix; node = (k, j) -> panels[k].points[j], hit = nothing,
                           hbox = nothing)
    Xs = Matrix{Float64}(targets)
    (isempty(gl) || size(Xs, 2) == 0) && return Xs
    hb = hbox === nothing ? _snap_hbox(panels, Xs) : hbox
    tree = KDTree(Matrix{Float64}(targets))
    for k in gl
        P = panels[k]
        h = max(1e-13 * _gl_diam(P), hb)
        for (j, y) in enumerate(P.points), t in inrange(tree, collect(y), h)
            Xs[:, t] .= node(k, j)
            hit === nothing || (hit[t] = (k, j))
        end
    end
    return Xs
end

# the snap radius's floor: 2^-48 × the largest coordinate extent of the panels' nodes and the targets (3 × Nt)
function _snap_hbox(panels, targets::AbstractMatrix)
    size(targets, 2) == 0 && return 0.0
    lo = vec(minimum(targets; dims = 2)); hi = vec(maximum(targets; dims = 2))
    for P in panels, y in P.points
        lo .= min.(lo, y); hi .= max.(hi, y)
    end
    return 2.0^-48 * maximum(hi .- lo)
end

"""
    potential_tensor(interface, σ, targets; quad_tol=1e-12, η_gcq=2.0, gcq_far=:max)

Single-layer potential u(x) = ∫ σ(y) / (4π|x - y|) dA(y) at `targets` (absolute coordinates), off or on the surface,
summed directly over all panels. The Gauss-Legendre × Gauss-Legendre panels ([`is_gl_panel`](@ref)): their node rule
plus SCTL's correction, [`sctl_gl_potential_corrections`](@ref)`(interface, gl, targets; tol = quad_tol)` (near-singular
rows, and SCTL's Duffy self row for a target on a node), so an interface with such panels needs `using SCTL`. A target
within max(1e-13 × the GL panel's size, 2^-48 × the extent of nodes and targets) of one of its nodes is moved onto the
node first. On a node of a GL panel whose `n_quad` is not one of SCTL's orders (4, 8, 12, 16, 20) there is no self
row: an `ArgumentError`. The GCQ edge and corner panels: their own rule where `DielectricBIE.gcq_near` calls the pair
far, else the product-integration row of `tensor_near_row` (accurate for targets close to edges and corners, down to
the floating-point resolution of the target position).
"""
function potential_tensor(interface::DielectricInterface{TensorPanel{T}, T}, σ::AbstractVector,
                          targets::AbstractVector; quad_tol = 1e-12, η_gcq = 2.0,
                          gcq_far::Symbol = :max) where T
    _check_gcq_far(gcq_far)                  # (here, not inside the threaded sum)
    panels = interface.panels
    offs = cumsum([0; num_points.(panels)])
    G(d) = 1 / (4π * sqrt(d[1]^2 + d[2]^2 + d[3]^2))
    gl = findall(is_gl_panel, panels)
    isgl = falses(length(panels)); isgl[gl] .= true
    X0 = Matrix{Float64}(undef, 3, length(targets))
    for (t, x) in enumerate(targets)
        X0[:, t] .= x
    end
    # a new name: X is captured by the threaded loop below, and a reassigned captured variable is boxed (type-unstable)
    X = _snap_to_gl_nodes(panels, gl, X0)
    # the GL×GL panels' correction (first, so that a missing SCTL fails before the sums)
    u = isempty(gl) ? zeros(T, size(X, 2)) : Vector{T}(sctl_gl_potential_corrections(interface, gl, X; tol = quad_tol) * σ)
    Threads.@threads :dynamic for it in axes(X, 2)
        x = (X[1, it], X[2, it], X[3, it])
        acc = zero(T)
        for (k, ps) in enumerate(panels)
            σk = view(σ, offs[k]+1:offs[k+1])
            if isgl[k]
                # the node rule without the node the target is on (r = 0), as in SCTL's correction
                for (j, y) in enumerate(ps.points)
                    r2 = (x[1] - y[1])^2 + (x[2] - y[2])^2 + (x[3] - y[3])^2
                    r2 == 0 || (acc += ps.weights[j] * σk[j] / (4π * sqrt(r2)))
                end
                continue
            end
            xl = x .- ps.anchor
            if !_gcq_isnear(ps, xl; quad_tol, η_gcq, gcq_far)
                for (j, y) in enumerate(ps.points)
                    acc += G(x .- y) * ps.weights[j] * σk[j]
                end
            else
                acc += dot(tensor_near_row(G, ps, xl), σk)
            end
        end
        u[it] += acc
    end
    return u
end
