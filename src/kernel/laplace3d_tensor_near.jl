# Product integration on `TensorPanel`s: tensor_near_row, the row of a target near a panel in the panel's node basis,
# by the old box walk (its leaf rules _tensor_leaf_map!, the clusters' moment tables), which the curved engine
# (gcq_curved_near.jl) shares and the tests and the study harness keep as a reference engine (the potentials are the one
# near builder's since Task 4.2); tensor_isfar, the complement of the near predicate gcq_near (solver/product_near.jl);
# laplace3d_DT_tensor_corrections, the raw FMM3D pairing's Dᵀ correction, an adapter over the one near builder
# (solver/near_blocks.jl); the forwarding adapters of the old snapping (the curved GCQPotential's, until Task 5.2), and
# potential_tensor, a wrapper of the builder's potentials.
#
# For a target near a source panel, the exact row
#     ∫_panel K(x - y) σ(y) dA(y),   σ in the panel's tensor interpolation space,
# is computed by tensor_near_row by product integration: a quadtree over the panel from one root per direction (the
# cluster of all fine segments of a GCQ rule, the one segment of a Gauss-Legendre rule, or each fine segment of a rule
# without clusters), subdivided until each leaf is farther than η·(its size) from the target; leaves use the clusters'
# moment rules, the segments' own nodes or 12-point Gauss-Legendre (Gauss-Jacobi for the weight x^pw on a leaf
# touching the edge) with the segments' Lagrange bases.

# distance from the target to the leaf [cu+ua, cu+ub] × [cv+va, cv+vb]; (tu, tv) are the
# target's offsets from (cu, cv) (zero when it projects inside the panel), h its height
_tensor_leaf_dist(p::TensorPanel, tu, tv, h, ua, ub, va, vb) =
    sqrt(((tu - clamp(tu, ua, ub)) * p.Lu)^2 + ((tv - clamp(tv, va, vb)) * p.Lv)^2 + h^2)

"""
    tensor_near_row(kern, p, xl; η=1.5, maxdepth=120)

Row r with Σ_k r_k σ_k ≈ ∫_p kern(x - y) σ(y) dA(y) for σ in the panel's tensor
interpolation space; `xl` is the target in p's anchor frame (x - p.anchor).

Product integration on a quadtree over the panel, subdivided until each leaf is
farther than η·(its size) from the target. In a GCQ direction the root is the
cluster of all fine segments, which splits into the cluster one segment shorter and
its last segment, so that the dyadic segments near the edge stay one leaf while the
target is far from them; a rule whose fine segments do not tile [0, 1] from 0 (no
clusters) has one root per fine segment, as the near traversal's (`_near_roots`).
Leaves use the clusters' moment rules, the segments' own nodes, or 12-point
Gauss-Legendre (Gauss-Jacobi on a leaf touching the edge) with the segments' Lagrange
bases, and add directly into the panel's node basis.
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
    r0 = xl .- p.o
    ut = dot(r0, p.eu) / p.Lu; vt = dot(r0, p.ev) / p.Lv; h = dot(r0, p.normal)
    cu = clamp(ut, 0.0, 1.0); cv = clamp(vt, 0.0, 1.0)
    tu = ut - cu; tv = vt - cv
    sep(ou, ov) = ((tu - ou) * p.Lu) .* p.eu .+ ((tv - ov) * p.Lv) .* p.ev .+ h .* p.normal
    nbu, nbv = size(ru.P, 2), size(rv.P, 2)
    M = view(ws.M, 1:nbu, 1:nbv); fill!(M, 0.0)
    Kb = ws.K; Tb = view(ws.T, 1:nbu, :); wsu = ws.u; wsv = ws.v
    # the roots of a direction, as offsets from c: the cluster of all fine segments, the one segment, or each fine
    # segment of a rule without clusters (its segments as given: the near traversal's roots, _near_roots)
    roots(r, tb, c) = !isempty(tb.clu) ? [(-length(r.segs), -c, 1 - c)] : length(r.segs) == 1 ? [(1, -c, 1 - c)] :
                      [(k, sa - c, sb - c) for (k, (sa, sb)) in enumerate(r.segs)]
    stack = ws.stack; empty!(stack)
    for (ku0, a0u, b0u) in roots(ru, tu_, cu), (kv0, a0v, b0v) in roots(rv, tv_, cv)
        push!(stack, (ku0, a0u, b0u, kv0, a0v, b0v, 0))
    end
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

# Forwarding adapters over _snap_targets (solver/near_blocks.jl) for the caller not yet on the one builder (the curved
# GCQPotential, admission = :tensor), deleted with it (Task 5.2). The targets (3 × Nt) moved onto the nodes of the
# panels `gl` they lie on to rounding: see _snap_targets. `node(k, j)`, when given: the coordinates a
# target on node j of panel k is given (that owner's element-local copy), else the stored node. `hit` (a vector of
# (k, j), one per target), when given, records the node each target was moved onto (its first owner, the lowest
# (panel, node) at its coordinate); `hbox` is _snap_hbox(panels, targets), computed by the caller when it passes it. The
# same as 2e740d4's but where snap balls overlap: there the nearest node, not the last in `gl` order.
function _snap_to_gl_nodes(panels, gl, targets::AbstractMatrix; node = nothing, hit = nothing, hbox = nothing)
    hb = hbox === nothing ? _snap_hbox(panels, targets) : hbox
    Xs, owners = _snap_targets(panels, :all, targets; eligible = gl, node, hbox = hb)
    node === nothing || (Xs = _owner_elem_coords(Xs, owners))
    if hit !== nothing
        for (t, ow) in enumerate(owners)
            isempty(ow) || (hit[t] = (ow[1].panel, ow[1].node))
        end
    end
    return Xs
end

# The curved engine's snap radius's floor: 2^-48 × the largest coordinate extent of the panels' nodes and the targets
# (3 × Nt), 2e740d4's. Not the mesh's (_snap_floor), because that engine's FMM3D far sum is unmatched: FMM3D skips the
# pairs closer than ~2^-51 × its box, which holds the targets, while the engine's node rule skips r = 0 only, so every
# such pair must be snapped onto r = 0 (a far target in the batch widens the box, and so must the radius). Deleted with
# the engine (Task 5.2), whose far sum then is the matched one's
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
summed directly over all panels: [`GCQPotential`](@ref)`(; quad_tol, η_gcq, gcq_far, far = :direct, scope = :gl)`'s
near rows (the one near builder) replacing the node rule of every GCQ edge or corner panel that
`DielectricBIE.gcq_near` calls near a target (so no near node term enters the sum and cancels: the replacement, not
far + correction), its own rule elsewhere. The Gauss-Legendre × Gauss-Legendre panels ([`is_gl_panel`](@ref)): their
node rule plus SCTL's correction (near-singular rows, and SCTL's Duffy self row for a target on a node), so an interface
with such panels needs `using SCTL`. A target within max(1e-13 × the GL panel's size, 2^-48 × the extent or magnitude
of the nodes' coordinates) of one of its nodes is moved onto the node first (only GL panels' nodes: `scope = :gl`); a
target on a node of any panel owns it (its self row). On a node of a GL panel whose `n_quad` is not one of SCTL's
orders (4, 8, 12, 16, 20) there is no self row: an `ArgumentError`. A target on a GCQ panel at one of its nodes gets
the panel's self row, at any other point of it (to the rounding of coordinates: within the mesh's floor of its plane)
the panel's row at its foot: the Duffy rectangle around it plus the traversal of the rest, or at a weighted rule's
endpoint the traversal to its depth cap; a target any farther off keeps its height (see [`GCQPotential`](@ref)). The
product panels' rows are contracted with σ batch by batch as the builder produces them, none kept; SCTL forms the
GL×GL panels' blocks for the whole target set at once (as before the builder), which are contracted and released as
they come.
"""
function potential_tensor(interface::DielectricInterface{TensorPanel{T}, T}, σ::AbstractVector,
                          targets::AbstractVector; quad_tol = 1e-12, η_gcq = 2.0,
                          gcq_far::Symbol = :max) where T
    panels = interface.panels
    offs = cumsum([0; num_points.(panels)])
    m = length(targets)
    X0 = Matrix{Float64}(undef, 3, m)
    for (t, x) in enumerate(targets)
        X0[:, t] .= x
    end
    # the builder's exact rows (node_rule = false) of the product panels; SCTL's blocks of the GL×GL ones, (SCTL's row)
    # − (their node rule, the coincident pair skipped); the targets snapped onto GL nodes only. Contracted with σ as
    # the builder produces them, one value per (panel, near target) [Codex P4 4(b)]
    q = GCQPotential(; quad_tol, η_gcq, gcq_far, far = :direct, scope = :gl)
    p = _near_potential(interface, X0, q; node_rule = false, contract = σ)
    X = p.Xs
    isgl = falses(length(panels)); isgl[findall(is_gl_panel, panels)] .= true
    # the product panels near each target (in panel order): their rows replace their node rule
    near = [Int[] for _ in 1:m]
    for k in eachindex(panels)
        isgl[k] && continue
        foreach(t -> push!(near[t], k), p.tsl[k])
    end
    u = zeros(T, m)
    Threads.@threads :dynamic for it in 1:m
        x1, x2, x3 = X[1, it], X[2, it], X[3, it]
        nk = near[it]
        acc = zero(T)
        for (k, ps) in enumerate(panels)
            isgl[k] || !insorted(k, nk) || continue
            # the node rule without the node the target is on (r = 0), as SCTL's correction leaves it
            for (j, y) in enumerate(ps.points)
                r2 = (x1 - y[1])^2 + (x2 - y[2])^2 + (x3 - y[3])^2
                r2 == 0 || (acc += ps.weights[j] * σ[offs[k] + j] / (4π * sqrt(r2)))
            end
        end
        u[it] = acc
    end
    # the near rows of the product panels, SCTL's corrections of the GL×GL ones
    for k in eachindex(panels)
        ts = p.tsl[k]
        isempty(ts) && continue
        u[ts] .+= p.vals[k]
    end
    return u
end
