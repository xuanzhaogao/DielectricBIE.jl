# Several axis-aligned boxes with GCQ edge panels, touching along faces, edges or vertices.
#
# The boxes are put on the rectilinear grid of all their face coordinates. Every grid cell has one
# permittivity (a box's, or the exterior `eps_out`), and every cell face with different
# permittivities on its two sides is an interface rectangle, meshed once: a face shared by two
# boxes is one ε_A | ε_B interface, not two coincident box-to-exterior surfaces. Each rectangle is
# meshed like a face of `single_dielectric_box3d_gcq`, in four quadrants, one per corner.
#
# Each grid edge is a 2D junction of the four cells around it. Its sectors (equal neighbouring
# quadrants merged) give the density powers (`junction_powers`; a perfectly conducting sector is
# a Dirichlet condition) and a weighted GCQ rule, used across the edge by every panel touching
# it. A straight interface (two half-planes, e.g. where a grid line crosses a face) is not
# singular, and panels are Gauss-Legendre across it. A quadrant is refined toward its corner
# `nlev` times only at a true vertex (the cells around the grid vertex are not invariant along
# any axis); at a point inside an edge or a face it is a single panel.
#
# The bodies of the total-charge constraints are the clusters of boxes joined by shared faces.
# Gauss's law fixes the charge inside a closed surface lying in the exterior, and a surface around
# one box of a face-sharing pair would cut through its neighbour. Boxes that touch only along
# edges or at vertices stay separate bodies.
#
# Perfect conductors are constrained on their own surfaces instead. Every closed conductor surface is
# a left null vector of the operator (Gauss's law inside the conductor), so a cluster holding two
# conductors, e.g. two conductors joined through a dielectric box, has two null modes, which one
# cluster row cannot fix. Each conductor gets the row of its free charge, Σ_d ε_d ∫ σ over its faces
# (ε_d the permittivity across the face). Conductors joined by a face or along an edge are one
# conductor: at different potentials an edge contact would carry a field ~ ΔV/r of infinite energy,
# so the edge rule (Dirichlet on both conductor sectors) holds one potential, and one row fixes their
# total charge. A vertex contact keeps them apart: there two potentials cost finite energy, each
# conductor's charge is its own degree of freedom, and a row on their sum would leave the system
# singular (Study 107 of dielectric_edge_singularity).

"""
    MultiBoxGCQ

GCQ mesh of several boxes from either box mesher:
- `interface` : the `DielectricInterface` (every interface rectangle meshed once)
- `bodies`    : node range of each cluster (boxes joined by shared faces)
- `clusters`  : box indices of each cluster
- `epses, eps_out` : box permittivities and the exterior one
- `grid, cellbox`  : snapped coordinates per axis and either the dense cell-to-box map (0 = exterior)
  or three occupied cell index ranges per input box
- `panel_boxes` : per panel, representative box on its `eps_in` and `eps_out` sides (0 = exterior)
- `conductors`  : box indices of each conductor (perfectly conducting boxes joined by faces or edges)
"""
struct MultiBoxGCQ{I <: DielectricInterface}
    interface::I
    bodies::Vector{UnitRange{Int}}
    clusters::Vector{Vector{Int}}
    epses::Vector{Float64}
    eps_out::Float64
    grid::NTuple{3, Vector{Float64}}
    cellbox::Union{Array{Int, 3}, Vector{NTuple{3, UnitRange{Int}}}}
    panel_boxes::Vector{NTuple{2, Int}}
    conductors::Vector{Vector{Int}}
end

Base.show(io::IO, m::MultiBoxGCQ) =
    print(io, "MultiBoxGCQ with $(length(m.epses)) boxes in $(length(m.clusters)) clusters, ",
          "$(length(m.interface.panels)) panels")

num_points(m::MultiBoxGCQ) = num_points(m.interface)

# density powers p = γ - 1 of a junction; a perfectly conducting sector (ε = Inf) is a Dirichlet
# condition, and each arc of dielectric sectors between conductors is a separate wedge
function _junction_density_powers(angs, es; gmax)
    k = findfirst(isinf, es)
    k === nothing && return junction_powers(angs, es; gmax) .- 1
    a = circshift(angs, -k); e = circshift(es, -k)       # a conductor sector last
    γ = Float64[]; arc = Int[]
    for j in eachindex(e)
        if isinf(e[j])
            isempty(arc) || append!(γ, junction_powers([a[arc]; 2pi - sum(a[arc])], [e[arc]; Inf]; gmax))
            empty!(arc)
        else
            push!(arc, j)
        end
    end
    return sort(γ) .- 1
end

# Merge consecutive equal quadrants and evaluate each junction in a canonical sector order.
function _box_junction_rule!(rules, q; tol, qmax, gmax, integers)
    k0 = findfirst(k -> q[k] != q[mod1(k - 1, 4)], 1:4)
    k0 === nothing && return nothing
    sectors = Tuple{Int, Float64}[]
    for j in 0:3
        e = q[mod1(k0 + j, 4)]
        if !isempty(sectors) && last(sectors)[2] == e
            sectors[end] = (last(sectors)[1] + 1, e)
        else
            push!(sectors, (1, e))
        end
    end
    n = length(sectors)
    n == 2 && sectors[1][1] == 2 && return nothing       # straight interface
    key = minimum(Tuple(sectors[mod1(k + d * j, n)] for j in 0:n-1)
                  for k in 1:n for d in (1, -1))
    return get!(rules, key) do
        angs = [s[1] * (pi / 2) for s in key]
        es = [s[2] for s in key]
        powers = _junction_density_powers(angs, es; gmax)
        flat_zero_wall = n > 2 && any(s -> s[1] == 2 && iszero(s[2]), key)
        rule = if flat_zero_wall
            # The interior reflects smoothly at the wall. Across the junction its wall trace can
            # have a kink, whose exterior Dirichlet extension has a logarithmic normal derivative.
            universal_gcq_rule(min(0.0, minimum(powers)); qmax = something(qmax, gmax), tol, integers)
        else
            edge_gcq_rule(powers; tol, qmax, integers)
        end
        gcq_tensor_rule(rule)
    end
end

"""
    multi_dielectric_box3d_gcq(boxes, epses, eps_out = 1.0; nlev = 2, n_quad = 8, tol = 1e-10,
                               qmax = nothing, gmax = 20.0, rhs = nothing, rhs_batch = nothing,
                               rhs_atol = 1e-10, max_depth = 30, integers = true) -> MultiBoxGCQ

Boxes `boxes = [(center = (x, y, z), Lx, Ly, Lz), ...]` (as for `multi_dielectric_box3d`) with
permittivities `epses` (`Inf` = perfect conductor) in a medium `eps_out`, meshed with
`TensorPanel`s. Boxes may share faces (meshed once, as ε_A | ε_B interfaces), edges or vertices,
but not overlap. Every edge gets the weighted GCQ rule of its own junction
(`edge_gcq_rule(junction_powers(...) .- 1; tol, qmax, integers)`, powers up to `gmax`); equal junctions
share one rule. Junctions on flat zero-permittivity walls use `universal_gcq_rule` to resolve the exterior
logarithmic terms in the single-layer density. `nlev`, `n_quad`, `rhs`, `rhs_atol` and `max_depth` are as in
`single_dielectric_box3d_gcq`; quadrants are refined toward true vertices only. `nlev` may also be a function
`(vertex, a1, a2) -> levels` of a true vertex (a 3-tuple) and the sides of one of its quadrants, called once per
quadrant: a per-vertex grading, e.g. to a common corner-panel size `h`, `ceil(Int, log2(max(a1, a2) / h))`. `rhs_batch(points, normals)`
(vectors of 3-tuples, returning the values) replaces the pointwise `rhs` by one evaluation per refinement level
over all panels, e.g. an FMM for a volume source. The face
coordinates of all boxes define the grid, so boxes that are offset against each other create
smaller rectangles. Solve with `solve_dielectric_boxes_gcq(mesh, sources)`.

`targets` (3 × M, points off the interface where the potential will be evaluated) switches on a
target-driven refinement after the RHS one: every panel that a target is near (`DielectricBIE.gcq_near` with
`quad_tol = target_tol`, `η_gcq = target_eta`, `gcq_far = target_far`) is split in the near direction(s),
up to `target_depth` levels and down to sides of `target_min_size`. For many targets (e.g. millions of
density points), `target_skin = δ` refines for the targets closest to the interface planes only (per cell of side
δ across each plane, the nearest one on each side): a target left near is corrected exactly by `GCQPotential`. Every target is then far from every
panel, so `GCQPotential` with the same three parameters uses the node rule alone there. The product builder applies
the same near test to the Gauss-Legendre × Gauss-Legendre panels.

Last, Gauss-Legendre × Gauss-Legendre panels are cut along their longer side to aspect ratio ≤ `GL_MAX_ASPECT`.
"""
function multi_dielectric_box3d_gcq(boxes::AbstractVector, epses::AbstractVector{<:Real},
                                    eps_out::Real = 1.0; nlev::Union{Integer, Function} = 2, n_quad = 8,
                                    tol::Real = 1e-10, qmax = nothing, gmax::Real = 20.0,
                                    rhs = nothing, rhs_batch = nothing, rhs_atol::Real = 1e-10, max_depth::Int = 30,
                                    targets = nothing, target_tol::Real = 1e-10, target_eta::Real = 2.0,
                                    target_far::Symbol = :direction, target_depth::Int = 20, target_min_size::Real = 0.0,
                                    target_skin::Real = 0.0, integers::Bool = true)
    length(boxes) == length(epses) || throw(ArgumentError("boxes and epses must have equal length"))
    isempty(boxes) && throw(ArgumentError("no boxes"))
    isinf(eps_out) && throw(ArgumentError("eps_out must be finite"))
    _check_gcq_far(target_far)               # here, not late inside the refinement's threaded loop
    T = Float64
    epses = Float64.(collect(epses)); eps_out = Float64(eps_out)
    lo = [ntuple(k -> T(b.center[k]) - T((b.Lx, b.Ly, b.Lz)[k]) / 2, 3) for b in boxes]
    hi = [ntuple(k -> T(b.center[k]) + T((b.Lx, b.Ly, b.Lz)[k]) / 2, 3) for b in boxes]
    scale = maximum(maximum(hi[i] .- lo[i]) for i in eachindex(boxes))
    htol = 1e-12 * scale
    # grid coordinates per axis (coordinates within htol merged)
    grid = ntuple(3) do k
        v = sort(vcat([l[k] for l in lo], [h[k] for h in hi]))
        g = [v[1]]
        for x in v[2:end]
            x - g[end] > htol && push!(g, x)
        end
        g
    end
    gidx(k, x) = (i = argmin(abs.(grid[k] .- x)); i)
    ncell = ntuple(k -> length(grid[k]) - 1, 3)
    cellbox = zeros(Int, ncell...)
    for b in eachindex(boxes)
        rg = ntuple(k -> gidx(k, lo[b][k]):gidx(k, hi[b][k])-1, 3)
        all(!isempty, rg) || throw(ArgumentError("box $b has zero size"))
        for I in CartesianIndices(rg)
            cellbox[I] == 0 || throw(ArgumentError("boxes $(cellbox[I]) and $b overlap"))
            cellbox[I] = b
        end
    end
    inside(I) = all(1 <= I[k] <= ncell[k] for k in 1:3)
    boxof(I) = inside(I) ? cellbox[I...] : 0
    mat(I) = (b = boxof(I); b == 0 ? eps_out : epses[b])
    unit(k) = ntuple(i -> i == k ? one(T) : zero(T), 3)
    shift(I, k, d) = ntuple(i -> i == k ? I[i] + d : I[i], 3)

    # clusters: boxes joined by shared faces (union-find; with equal permittivities the shared
    # face is not an interface, but the two boxes still form one body)
    parent = collect(eachindex(boxes))
    root(b) = (while parent[b] != b; parent[b] = parent[parent[b]]; b = parent[b]; end; b)
    for ax in 1:3, I in CartesianIndices(ncell)
        b1 = cellbox[I]; b2 = boxof(shift(Tuple(I), ax, 1))
        (b1 != 0 && b2 != 0 && b1 != b2) || continue
        parent[root(b1)] = root(b2)
    end
    roots = unique(root.(eachindex(boxes)))
    clusters = [[b for b in eachindex(boxes) if root(b) == r] for r in roots]
    clusterof = Dict(b => c for (c, cl) in enumerate(clusters) for b in cl)
    # conductors: perfectly conducting boxes joined by a face or an edge (cells within one step along at most two
    # axes); a vertex contact does not join them (see the file header)
    pec = [b for b in eachindex(boxes) if isinf(epses[b])]
    cparent = Dict(b => b for b in pec)
    croot(b) = (while cparent[b] != b; cparent[b] = cparent[cparent[b]]; b = cparent[b]; end; b)
    for I in CartesianIndices(ncell)
        b1 = cellbox[I]
        (b1 != 0 && isinf(epses[b1])) || continue
        for d in Iterators.product(-1:1, -1:1, -1:1)
            1 <= sum(abs, d) <= 2 || continue
            b2 = boxof(Tuple(I) .+ d)
            (b2 != 0 && b2 != b1 && isinf(epses[b2])) || continue
            r1, r2 = croot(b1), croot(b2)
            r1 != r2 && (cparent[r1] = r2)
        end
    end
    conductors = [[b for b in pec if croot(b) == r] for r in unique(croot.(pec))]

    # GCQ rules: one per distinct junction (sectors up to rotation and reflection)
    glcache = Dict{Int, TensorRule1D}()
    glk(k) = (n = n_quad isa Integer ? n_quad : n_quad(k); get!(() -> gl_tensor_rule(n), glcache, n))
    rules = Dict{Tuple, TensorRule1D}()
    edgecache = Dict{Tuple{Int, NTuple{3, Int}}, Union{Nothing, TensorRule1D}}()
    # rule across the grid edge along axis e from grid vertex V to V + unit(e); nothing if smooth
    function edgerule(e, V)
        get!(edgecache, (e, V)) do
            a, b = mod1(e + 1, 3), mod1(e + 2, 3)
            c0 = ntuple(i -> i == e ? V[e] : V[i] - 1, 3)                 # cell at (-a, -b)
            # quadrants counter-clockwise in the (a, b) plane, from (+a, +b)
            q = map(((1, 1), (0, 1), (0, 0), (1, 0))) do (da, db)
                mat(shift(shift(c0, a, da), b, db))
            end
            return _box_junction_rule!(rules, q; tol, qmax, gmax, integers)
        end
    end
    # a grid vertex is a true vertex unless the cells around it are invariant along some axis
    function truevertex(V)
        oct(d) = mat(ntuple(i -> V[i] - 1 + d[i], 3))
        ds = [(d1, d2, d3) for d1 in 0:1, d2 in 0:1, d3 in 0:1]
        return !any(k -> all(oct(d) == oct(ntuple(i -> i == k ? 1 : d[i], 3)) for d in ds if d[k] == 0), 1:3)
    end

    planeid(ax, x) = Int(hash((ax, round(x, digits = 12))) >> 2)
    cpanels = [TensorPanel{T}[] for _ in clusters]
    ceps_in = [T[] for _ in clusters]; ceps_out = [T[] for _ in clusters]
    cboxes = [NTuple{2, Int}[] for _ in clusters]
    # quadrants for the batched RHS refinement, with their cluster, permittivities and boxes (eps_in side, eps_out side)
    pending = Tuple{Int, T, T, Vector{TensorPanel{T}}, TensorRule1D, NTuple{2, Int}}[]
    for ax in 1:3
        t1, t2 = [k for k in 1:3 if k != ax]
        for p in eachindex(grid[ax]), i in 1:ncell[t1], j in 1:ncell[t2]
            Ip = ntuple(k -> k == ax ? p : (k == t1 ? i : j), 3)            # cell on the + side
            Im = shift(Ip, ax, -1)
            mat(Im) == mat(Ip) && continue
            # normal out of the box with the larger index (the exterior has index 0): outward on
            # outer faces, as in single_dielectric_box3d_gcq, so τ has one sign per body.
            # Mixed orientations give an equivalent system whose rows of flipped sign spread the
            # spectrum to both sides of 0 and slow GMRES (and defeat near-row reuse).
            bm, bp = boxof(Im), boxof(Ip)
            sg = bm > bp ? 1 : -1
            nrm = sg .* unit(ax)
            em, ep = sg > 0 ? (mat(Im), mat(Ip)) : (mat(Ip), mat(Im))    # eps_in, eps_out
            bio = sg > 0 ? (bm, bp) : (bp, bm)                            # their boxes
            c = clusterof[max(bm, bp)]
            fid = planeid(ax, grid[ax][p])
            a1 = (grid[t1][i+1] - grid[t1][i]) / 2
            a2 = (grid[t2][j+1] - grid[t2][j]) / 2
            for s1 in 0:1, s2 in 0:1
                V = ntuple(k -> k == ax ? p : (k == t1 ? i + s1 : j + s2), 3)
                cpt = ntuple(k -> grid[k][V[k]], 3)
                d1 = (1 - 2s1) .* unit(t1)                                 # into the face
                d2 = (1 - 2s2) .* unit(t2)
                g1 = edgerule(t1, ntuple(k -> k == t1 ? i : V[k], 3))      # edge along d1
                g2 = edgerule(t2, ntuple(k -> k == t2 ? j : V[k], 3))      # edge along d2
                nl = truevertex(V) ? (nlev isa Integer ? Int(nlev) : Int(nlev(cpt, a1, a2))) : 0
                nl >= 0 || throw(ArgumentError("nlev at the vertex $cpt is $nl"))
                quad = TensorPanel{T}[]
                b1, b2 = a1, a2
                for k in 1:nl
                    b1, b2 = b1 / 2, b2 / 2
                    gl = glk(k)
                    push!(quad, TensorPanel(nrm, cpt, b1 .* d1, d2, d1, b2, b1, something(g1, gl), gl,
                                            g1 === nothing ? :gl : :edge, fid))
                    push!(quad, TensorPanel(nrm, cpt, b2 .* d2, d1, d2, b1, b2, something(g2, gl), gl,
                                            g2 === nothing ? :gl : :edge, fid))
                    push!(quad, TensorPanel(nrm, cpt, b1 .* d1 .+ b2 .* d2, d1, d2, b1, b2, gl, gl, :gl, fid))
                end
                # corner: u along d1 is measured from the edge along d2, v from the edge along d1
                glc = glk(max(nl, 1))
                push!(quad, TensorPanel(nrm, cpt, (zero(T), zero(T), zero(T)), d1, d2, b1, b2,
                                        something(g2, glc), something(g1, glc),
                                        g1 === nothing && g2 === nothing ? :gl : :corner, fid))
                # a pointwise rhs refines here; rhs_batch and targets refine below, all quadrants together
                if rhs !== nothing && rhs_batch === nothing
                    quad = _gcq_rhs_refine(quad, rhs, T(rhs_atol), max_depth, glc, glc, glc)
                end
                push!(pending, (c, em, ep, quad, glc, bio))
            end
        end
    end
    quads = [q for (_, _, _, q, _, _) in pending]
    if rhs_batch !== nothing
        quads = _gcq_rhs_refine_batched([(q, glc, glc) for (q, (_, _, _, _, glc, _)) in zip(quads, pending)],
                                        rhs_batch, T(rhs_atol), max_depth)
    end
    if targets !== nothing
        quads = _gcq_target_refine([(q, glc, glc) for (q, (_, _, _, _, glc, _)) in zip(quads, pending)], targets;
                                   quad_tol = target_tol, η_gcq = target_eta, gcq_far = target_far,
                                   max_depth = target_depth, min_size = target_min_size, skin = target_skin)
    end
    # GL×GL panels cut to the aspect limit after all refinement, before the per-panel permittivities and the bodies
    quads = map(_split_gl_aspect, quads)
    for ((c, em, ep, _, _, bio), quad) in zip(pending, quads)
        append!(cpanels[c], quad)
        append!(ceps_in[c], fill(em, length(quad)))
        append!(ceps_out[c], fill(ep, length(quad)))
        append!(cboxes[c], fill(bio, length(quad)))
    end
    interface = DielectricInterface(reduce(vcat, cpanels), reduce(vcat, ceps_in), reduce(vcat, ceps_out))
    offs = cumsum([0; [sum(num_points, ps; init = 0) for ps in cpanels]])
    bodies = [offs[c]+1:offs[c+1] for c in eachindex(clusters)]
    return MultiBoxGCQ(interface, bodies, clusters, epses, eps_out, grid, cellbox, reduce(vcat, cboxes), conductors)
end

_multibox_cell(cells::Array{Int, 3}, I) = checkbounds(Bool, cells, I...) ? cells[I...] : 0
function _multibox_cell(ranges::Vector{NTuple{3, UnitRange{Int}}}, I)
    b = findfirst(r -> all(k -> I[k] in r[k], 1:3), ranges)
    return something(b, 0)
end

# box index of the cell containing x (0 = exterior); error if x lies on an interface
function _multibox_locate(m::MultiBoxGCQ, x; rtol = 1e-10)
    h = rtol * maximum(g[end] - g[1] for g in m.grid)
    boxof(I) = _multibox_cell(m.cellbox, I)
    matof(I) = (b = boxof(I); b == 0 ? m.eps_out : m.epses[b])
    # cells whose closure contains x: on a grid plane, the cells on both sides of it
    cand = ntuple(3) do k
        g = argmin(abs.(m.grid[k] .- x[k]))
        abs(m.grid[k][g] - x[k]) <= h ? (g - 1:g) : (searchsortedlast(m.grid[k], x[k]):searchsortedlast(m.grid[k], x[k]))
    end
    cells = [Tuple(I) for I in CartesianIndices(cand)]
    all(matof(I) == matof(cells[1]) for I in cells) ||
        throw(ArgumentError("source point $x lies on an interface"))
    return maximum(boxof, cells)
end

"""
    source_permittivity(mesh::MultiBoxGCQ, x)

Permittivity at the point `x` (a box's, or `eps_out`); throws if `x` lies on an interface.
"""
function source_permittivity(m::MultiBoxGCQ, x)
    b = _multibox_locate(m, x)
    return b == 0 ? m.eps_out : m.epses[b]
end

"""
    box_charge_constraints(mesh::MultiBoxGCQ, sources) -> Vector{ChargeConstraint}

Charge constraints for `solve_dielectric_box3d_gcq(...; constraints)`:
- one per cluster of face-sharing boxes without a perfect conductor: the total charge
  Q_c = Σ_{sources q inside the cluster} q (1/ε_out − 1/ε(q)), the charge inside a closed surface around the cluster
  (`g` the quadrature weights on its nodes, `u = 1/|∂c|`);
- one per conductor (`mesh.conductors`: perfectly conducting boxes joined by faces or edges), on its own surface:
  its free charge Σ_d ε_d ∫_{faces on d} σ = 0 (a floating neutral conductor; ε_d the permittivity across the face),
  `g = ε_d w / ε̄` with ε̄ the conductor's area-weighted mean ε_d, and `u = s / |∂K|` with `s = ±1` where the node's
  normal leaves (enters) the conductor, so that `ℓᵀu = 1` for its left null vector ℓ = s w. A cluster holding a
  conductor has no total-charge row of its own: its conductors' rows fix it.

Conductors touching only at a vertex are separate conductors, each neutral. A source inside a perfect conductor is not
allowed.
"""
function box_charge_constraints(m::MultiBoxGCQ, sources)
    srcs = sources isa PointSource ? [sources] : collect(sources)
    Q = zeros(length(m.clusters))
    for s in srcs
        b = _multibox_locate(m, s.point)
        b == 0 && continue
        isinf(m.epses[b]) && throw(ArgumentError("a source inside a perfect conductor is not allowed"))
        c = findfirst(cl -> b in cl, m.clusters)
        Q[c] += s.charge * (1 / m.eps_out - 1 / m.epses[b])
    end
    itf = m.interface
    w = all_weights(itf)
    cons = ChargeConstraint[]
    for (c, cl) in enumerate(m.clusters)
        any(b -> isinf(m.epses[b]), cl) && continue
        nodes = collect(m.bodies[c])
        push!(cons, ChargeConstraint(nodes, w[nodes], fill(1 / sum(w[nodes]), length(nodes)), Q[c]))
    end
    offs = cumsum([0; [num_points(p) for p in itf.panels]])
    for K in m.conductors
        nodes = Int[]; sg = Float64[]; εd = Float64[]
        for (k, (bi, bo)) in enumerate(m.panel_boxes)
            s = bi in K ? 1.0 : bo in K ? -1.0 : 0.0
            s == 0 && continue
            r = offs[k]+1:offs[k+1]
            append!(nodes, r)
            append!(sg, fill(s, length(r)))
            append!(εd, fill(s > 0 ? itf.eps_out[k] : itf.eps_in[k], length(r)))
        end
        wk = w[nodes]; area = sum(wk)
        ε̄ = dot(εd, wk) / area
        push!(cons, ChargeConstraint(nodes, (εd ./ ε̄) .* wk, sg ./ area, 0.0))
    end
    return cons
end
