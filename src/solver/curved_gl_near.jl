# SCTL element orders supported by the curved engine's Gauss-Legendre panels.
const _CURVED_GL_ORDERS = (4, 8, 12, 16, 20)

function _curved_gl_order(P::CurvedPanel, k::Integer)
    nu, nv = length(P.ru.x), length(P.rv.x)
    nu == nv && nu in _CURVED_GL_ORDERS ||
        throw(ArgumentError("curved GL×GL panel $k has $nu × $nv nodes. Curved GL panels need the same order in " *
                            "u and v and an order supported by SCTL on this branch ($_CURVED_GL_ORDERS). " *
                            "Curved work continues on perf/curved-builder."))
    return nu
end

_empty_curved_near_blocks(ps) = ([Int[] for _ in ps], [zeros(0, num_points(P)) for P in ps])

"""
    _curved_gl_near_blocks(interface, gl, kernel, X, Nrm, owners; tol, policy) -> (tsl, blocks)

Replacement point for the curved builder (`perf/curved-builder`). Build the curved engine's GL×GL rows
with SCTL elements and subtract the node rule under `policy`. Each source panel in `gl` gets a list of
target indices and a block with one row per listed target. `kernel = :dt` takes one normal per
target in `Nrm`, and `kernel = :sl` takes `nothing`.

Each element receives its own coordinates for targets that own one of its nodes, so it gets
SCTL's Duffy self row even when that coordinate is shared with another element. The far sum
and node-rule subtraction both use the common coordinates in `X`.
"""
function _curved_gl_near_blocks(interface::DielectricInterface{<:CurvedPanel}, gl::AbstractVector{<:Integer},
                                kernel::Symbol, X::Matrix{Float64}, Nrm, owners::AbstractVector;
                                tol::Real, policy::_NodeRulePolicy)
    kernel in (:dt, :sl) || throw(ArgumentError("curved GL×GL quadrature: kernel must be :dt or :sl"))
    ps = interface.panels
    tsl, blocks = _empty_curved_near_blocks(ps)
    isempty(gl) && return tsl, blocks
    m = size(X, 2)
    length(owners) == m || throw(DimensionMismatch("curved GL×GL quadrature: one owner list per target is required"))
    kernel === :dt && (Nrm === nothing || size(Nrm) != size(X)) &&
        throw(DimensionMismatch("curved GL×GL quadrature: Dᵀ needs a normal per target"))
    tol > 0 || throw(ArgumentError("curved GL×GL quadrature: tol must be positive"))

    by_order = Dict{Int, Vector{Int}}()
    for k in unique(gl)
        P = ps[k]
        is_gl_panel(P) || throw(ArgumentError("curved GL×GL quadrature: panel $k has a GCQ rule"))
        check_gl_aspect(P, Int(k))
        order = _curved_gl_order(P, k)
        push!(get!(() -> Int[], by_order, order), k)
    end

    hb = _snap_floor(ps)
    quad = ElemQuadrature(kernel === :dt ? Laplace3D_FxdU() : Laplace3D_FxU())
    try
        for p in sort!(collect(keys(by_order)))
            ids = by_order[p]
            el = QuadElemList(p, length(ids)) do e, u, v
                P = ps[ids[e]]
                collect(P.anchor .+ curved_lpoint(P, u, v))
            end
            try
                Xe, Ne = node_coord(el)
                sgn = Vector{Float64}(undef, length(ids))
                for (e, k) in enumerate(ids)
                    P = ps[k]
                    off = (e - 1) * p^2
                    d = maximum(j -> norm(Xe[:, off + j] .- collect(P.points[j])), 1:p^2)
                    d <= 1e-13 * _gl_diam(P) ||
                        throw(ArgumentError("curved GL×GL quadrature: panel $k: its nodes are not those of SCTL's " *
                                            "order-$p element (off by $d): not Gauss-Legendre nodes?"))
                    sgn[e] = sign(sum(dot(Ne[:, off + j], collect(P.normals[j])) for j in 1:p^2))
                end
                m == 0 && continue

                radius = far_field_nodes(el; tol).radius
                nl = near_list(Xe, radius, p^2, X)
                zrows = [Int[] for _ in ids]
                if kernel === :dt
                    nl = _curved_gl_dt_near_list(nl, zrows, ids, ps, X, Nrm, owners, hb, policy)
                end
                Xa, Na, nla = _curved_gl_elem_targets(ids, p^2, Xe, nl, X, Nrm, owners)
                rows = kernel === :dt ? near_blocks(quad, el, nla, Xa; normals = Na, tol) :
                                        near_blocks(quad, el, nla, Xa; tol)
                Threads.@threads :dynamic for e in eachindex(ids)
                    k = ids[e]
                    P = ps[k]
                    ts = collect(near_targets(nl, e))
                    # SCTL returns -Dᵀ, using the element's normal for a self row.
                    A = kernel === :dt ? rows[e] .* [_owns(owners[t], k) ? -sgn[e] : -1.0 for t in ts] : rows[e]
                    _sub_node_rule!(A, P.points, P.weights, ts, X, Nrm, kernel, policy)
                    if !isempty(zrows[e])
                        zt = zrows[e]
                        Z = zeros(length(zt), size(A, 2))
                        _sub_node_rule!(Z, P.points, P.weights, zt, X, Nrm, kernel, policy)
                        targets = [ts; zt]
                        perm = sortperm(targets)
                        ts = targets[perm]
                        A = [A; Z][perm, :]
                    end
                    tsl[k] = ts
                    blocks[k] = A
                end
            finally
                close(el)
            end
        end
    finally
        close(quad)
    end
    return tsl, blocks
end

# A bilinear polyhedron panel has zero Dᵀ for coplanar targets with parallel normals.
# Keep a zero accurate row only where it must cancel a nonzero node rule in the far sum.
function _curved_gl_dt_near_list(nl, zrows, ids, ps, X, Nrm, owners, hb, policy)
    ptr = [1]
    trg = Int[]
    for (e, k) in enumerate(ids)
        P = ps[k]
        if P isa CurvedPanel{<:_BilinearMap}
            pn = P.normals[1]
            y = P.points[1]
            for t in near_targets(nl, e)
                x1, x2, x3 = X[1, t], X[2, t], X[3, t]
                h = pn[1] * (x1 - y[1]) + pn[2] * (x2 - y[2]) + pn[3] * (x3 - y[3])
                nt = pn[1] * Nrm[1, t] + pn[2] * Nrm[2, t] + pn[3] * Nrm[3, t]
                if _owns(owners[t], k) || (abs(h) <= hb && abs(nt) >= 1 - 1e-12)
                    Z = zeros(1, num_points(P))
                    _sub_node_rule!(Z, P.points, P.weights, [t], X, Nrm, :dt, policy)
                    all(iszero, Z) || push!(zrows[e], t)
                else
                    push!(trg, t)
                end
            end
        else
            append!(trg, near_targets(nl, e))
        end
        push!(ptr, length(trg) + 1)
    end
    return NearList(ptr, trg, nl.ntrg)
end

# Append a copy of each owned target at its element's node. Select the first node of
# that panel in the owner list (the lowest node index at the shared coordinate).
function _curved_gl_elem_targets(ids, p2, Xe, nl, X, Nrm, owners)
    m = size(X, 2)
    trg = copy(nl.trg)
    extra = Int[]
    xe = Float64[]
    for (e, k) in enumerate(ids)
        for i in nl.ptr[e]:nl.ptr[e + 1] - 1
            t = nl.trg[i]
            j = findfirst(o -> o.panel == k, owners[t])
            j === nothing && continue
            push!(extra, t)
            append!(xe, view(Xe, :, (e - 1) * p2 + owners[t][j].node))
            trg[i] = m + length(extra)
        end
    end
    isempty(extra) && return X, Nrm, nl
    return hcat(X, reshape(xe, 3, :)), Nrm === nothing ? nothing : hcat(Nrm, Nrm[:, extra]),
           NearList(nl.ptr, trg, m + length(extra))
end
