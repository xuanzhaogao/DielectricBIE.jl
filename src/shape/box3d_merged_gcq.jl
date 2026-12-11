# Per-plane GCQ meshes for layout windows. Sweep the faces incident on a plane and merge runs of the
# same ordered material pair. A sweep boundary only persists where it changes the local rectangular
# decomposition. T-junctions between the rectangles are allowed.
#
# After vertex grading, require both sides of a panel to be at most grade times its Euclidean distance
# to the nearest disjoint feature. Features are rectangles on other planes and physical junction
# edges and vertices in the panel's plane. A feature meeting the closed panel supplies its own edge
# or vertex resolution and is excluded from the distance test. This resolves short length scales
# near other interfaces and the variation along an edge near its ends, independently of the input
# box cuts. GL × GL panels also obey the shared aspect limit.

const _MergedCell = NTuple{3, Int}
const _MergedBounds = NTuple{3, UnitRange{Int}}
const _MergedPoint = NTuple{3, Float64}
const _MergedPair = NTuple{2, Int}

_merged_axes(ax) = ax == 1 ? (2, 3) : ax == 2 ? (1, 3) : (1, 2)
_merged_unit(ax) = ntuple(k -> Float64(k == ax), 3)
_merged_coord(grid, i) = ntuple(k -> grid[k][i[k]], 3)

# The occupied cell intervals use the same snapped coordinate indices as the dense mesher.
function _merged_box_bounds(boxes)
    lo = [ntuple(k -> Float64(b.center[k]) - Float64((b.Lx, b.Ly, b.Lz)[k]) / 2, 3) for b in boxes]
    hi = [ntuple(k -> Float64(b.center[k]) + Float64((b.Lx, b.Ly, b.Lz)[k]) / 2, 3) for b in boxes]
    scale = maximum(maximum(h .- l) for (l, h) in zip(lo, hi))
    htol = 1e-12 * scale
    grid = ntuple(3) do k
        values = sort([getindex.(lo, k); getindex.(hi, k)])
        g = [first(values)]
        for x in values
            x - last(g) > htol && push!(g, x)
        end
        g
    end
    ranges = [_MergedBounds(ntuple(k -> argmin(abs.(grid[k] .- l[k])):argmin(abs.(grid[k] .- h[k]))-1, 3))
              for (l, h) in zip(lo, hi)]
    for (b, r) in enumerate(ranges)
        any(isempty, r) && throw(ArgumentError("box $b has zero size"))
    end
    return grid, ranges, scale
end

function _merged_groups(ranges, epses)
    parents = collect(eachindex(ranges))
    pec = copy(parents)
    function root(p, b)
        while p[b] != b
            p[b] = p[p[b]]
            b = p[b]
        end
        return b
    end
    for j in eachindex(ranges), i in 1:j-1
        a, b = ranges[i], ranges[j]
        widths = ntuple(k -> min(last(a[k]), last(b[k])) - max(first(a[k]), first(b[k])) + 1, 3)
        minimum(widths) < 0 && continue
        nzero = count(iszero, widths)
        nzero == 0 && throw(ArgumentError("boxes $i and $j overlap"))
        nzero == 1 && (parents[root(parents, j)] = root(parents, i))
        if nzero <= 2 && isinf(epses[i]) && isinf(epses[j])
            pec[root(pec, j)] = root(pec, i)
        end
    end
    function groups(p, ids)
        sets = Dict{Int, Int}()
        result = Vector{Int}[]
        for b in ids
            c = get!(sets, root(p, b), length(result) + 1)
            c > length(result) && push!(result, Int[])
            push!(result[c], b)
        end
        return result
    end
    return groups(parents, eachindex(ranges)), groups(pec, findall(isinf, epses))
end

struct _MergedFace
    lo::_MergedCell
    hi::_MergedCell
    boxes::_MergedPair
end

# Active faces are disjoint on each side. Sweep tangential strips, then extend a matching
# run across adjacent strips. Representatives on each side retain their material and belong
# to the same body (and, for a conductor, the same connected conductor) throughout the run.
function _merged_plane(ranges, mat, ax, p, below, above)
    a, b = _merged_axes(ax)
    incident = [below; above]
    ends(k, ids) = sort!(unique!([v for i in ids for v in (first(ranges[i][k]), last(ranges[i][k]) + 1)]))
    xs = ends(a, incident)
    faces = _MergedFace[]
    previous = Dict{Tuple{Int, Int, Float64, Float64}, Int}()
    pos(x, y) = ntuple(k -> k == ax ? p : k == a ? x : y, 3)
    for (x, x1) in zip(xs, @view xs[2:end])
        minus = [i for i in below if x in ranges[i][a]]
        plus = [i for i in above if x in ranges[i][a]]
        sort!(minus; by = i -> first(ranges[i][b]))
        sort!(plus; by = i -> first(ranges[i][b]))
        ys = ends(b, [minus; plus])
        runs = _MergedFace[]
        im = ip = 1
        for (y, y1) in zip(ys, Iterators.drop(ys, 1))
            while im <= length(minus) && last(ranges[minus[im]][b]) < y
                im += 1
            end
            while ip <= length(plus) && last(ranges[plus[ip]][b]) < y
                ip += 1
            end
            bm = im <= length(minus) && y in ranges[minus[im]][b] ? minus[im] : 0
            bp = ip <= length(plus) && y in ranges[plus[ip]][b] ? plus[ip] : 0
            em, ep = mat(bm), mat(bp)
            em == ep && continue
            # Coalesce along y even when the constituent box IDs change.
            if !isempty(runs)
                f = last(runs)
                if f.hi[b] == y && (mat(f.boxes[1]), mat(f.boxes[2])) == (em, ep)
                    runs[end] = _MergedFace(f.lo, pos(x1, y1), f.boxes)
                    continue
                end
            end
            push!(runs, _MergedFace(pos(x, y), pos(x1, y1), (bm, bp)))
        end
        next = empty(previous)
        for f in runs
            key = (f.lo[b], f.hi[b], mat(f.boxes[1]), mat(f.boxes[2]))
            j = get(previous, key, 0)
            if j == 0
                push!(faces, f)
                j = length(faces)
            else
                old = faces[j]
                faces[j] = _MergedFace(old.lo, f.hi, old.boxes)
            end
            next[key] = j
        end
        previous = next
    end
    return faces
end

struct _MergedEdge
    lo::Int
    hi::Int
    q::NTuple{4, Float64}
end

# A genuine junction segment lies on at least one input box edge. The intervals on
# its line are determined only by boxes covering the four adjacent cell columns.
function _merged_edges(ranges, mat)
    edges = Dict{Tuple{Int, Int, Int}, Vector{_MergedEdge}}()
    vertices = Set{_MergedCell}()
    for e in 1:3
        a, b = _merged_axes(e)
        lines = Set((i, j) for r in ranges for i in (first(r[a]), last(r[a]) + 1)
                                          for j in (first(r[b]), last(r[b]) + 1))
        for (i, j) in lines
            cols = map(((i, j), (i - 1, j), (i - 1, j - 1), (i, j - 1))) do (u, v)
                ids = [k for (k, r) in enumerate(ranges) if u in r[a] && v in r[b]]
                sort!(ids; by = k -> first(ranges[k][e]))
            end
            cuts = sort!(unique!([x for col in cols for k in col
                                    for x in (first(ranges[k][e]), last(ranges[k][e]) + 1)]))
            segs = _MergedEdge[]
            head = ones(Int, 4)
            for (x, y) in zip(cuts, Iterators.drop(cuts, 1))
                q = ntuple(4) do k
                    col = cols[k]
                    while head[k] <= length(col) && last(ranges[col[head[k]]][e]) < x
                        head[k] += 1
                    end
                    l = head[k]
                    return mat(l <= length(col) && x in ranges[col[l]][e] ? col[l] : 0)
                end
                # Invariance across either transverse axis gives a smooth interface.
                ((q[1] == q[2] && q[3] == q[4]) || (q[1] == q[4] && q[2] == q[3])) && continue
                if !isempty(segs) && last(segs).hi == x && last(segs).q == q
                    segs[end] = _MergedEdge(last(segs).lo, y, q)
                else
                    push!(segs, _MergedEdge(x, y, q))
                end
            end
            isempty(segs) && continue
            edges[(e, i, j)] = segs
            for s in segs, t in (s.lo, s.hi)
                push!(vertices, ntuple(k -> k == e ? t : k == a ? i : j, 3))
            end
        end
    end
    return edges, vertices
end

# Split only at junction changes along the two boundary lines of this strip.
function _merged_face_cuts(f, e, t, edges)
    v = [f.lo[e], f.hi[e]]
    i, j = _merged_axes(e)
    for s in (f.lo[t], f.hi[t])
        V = Base.setindex(f.lo, s, t)
        segs = get(edges, (e, V[i], V[j]), nothing)
        segs === nothing && continue
        for seg in segs, x in (seg.lo, seg.hi)
            f.lo[e] < x < f.hi[e] && push!(v, x)
        end
    end
    return sort!(unique!(v))
end

# The angular solution on a nonzero dielectric arc has a Dirichlet end at Inf
# and a Neumann end at zero. The homogeneous continuation in a zero sector
# has Dirichlet ends (both endpoint traces are prescribed by its neighbours).
function _merged_zero_powers(angs, es, gmax)
    γ = Float64[]
    for k in eachindex(es)
        if iszero(es[k])
            append!(γ, (n * pi / angs[k] for n in 1:floor(Int, gmax * angs[k] / pi)))
        end
        (iszero(es[k]) || isinf(es[k])) || continue
        arc = Int[]
        j = mod1(k + 1, length(es))
        while isfinite(es[j]) && !iszero(es[j])
            push!(arc, j)
            j = mod1(j + 1, length(es))
        end
        isempty(arc) && continue
        function det(g)
            u, flux = iszero(es[k]) ? (1.0, 0.0) : (0.0, 1.0)
            for i in arc
                s, c = sincos(g * angs[i])
                u, flux = c * u + (s / es[i]) * flux, -es[i] * s * u + c * flux
            end
            return iszero(es[j]) ? flux : u
        end
        append!(γ, _chebyshev_roots(det, range(1e-3, Float64(gmax); length = 200_000)))
    end
    return sort!(γ) .- 1
end

function _merged_edge_rule!(rules, q; tol, qmax, gmax, integers)
    k0 = findfirst(k -> q[k] != q[mod1(k - 1, 4)], 1:4)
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
    key = minimum(Tuple(s[mod1(k + d * j, n)] for j in 0:n-1)
                  for k in 1:n for (s, d) in ((sectors, 1), (sectors, -1)))
    return get!(rules, key) do
        angs = [s[1] * (pi / 2) for s in sectors]
        es = last.(sectors)
        pw = any(iszero, es) ? _merged_zero_powers(angs, es, gmax) : _junction_density_powers(angs, es; gmax)
        gcq_tensor_rule(edge_gcq_rule(pw; tol, qmax, integers))
    end
end

struct _MergedFeature
    lo::_MergedPoint
    hi::_MergedPoint
end

function _merged_plane_features(grid, ax, p, planes, edges, vertices)
    features = _MergedFeature[]
    for ((other, x), faces) in planes
        (other, x) == (ax, p) && continue
        for f in faces
            push!(features, _MergedFeature(_merged_coord(grid, f.lo), _merged_coord(grid, f.hi)))
        end
    end
    for ((e, i, j), segs) in edges
        e == ax && continue
        a, b = _merged_axes(e)
        (a == ax ? i : j) == p || continue
        for s in segs
            point(t) = ntuple(k -> grid[k][k == e ? t : k == a ? i : j], 3)
            push!(features, _MergedFeature(point(s.lo), point(s.hi)))
        end
    end
    for v in vertices
        v[ax] == p || continue
        x = _merged_coord(grid, v)
        push!(features, _MergedFeature(x, x))
    end
    return features
end

function _merged_refine!(out, normal, anchor, u, v, o, Lu, Lv, ru, rv, gl, fid, features, grade, slack)
    short, long = minmax(Lu, Lv)
    pieces = ru === nothing && rv === nothing ? _gl_pieces(long / short) : 1
    if pieces == 1 && isfinite(grade)
        corner = o .+ Lu .* u .+ Lv .* v
        lo, hi = min.(o, corner), max.(o, corner)
        limit2 = (long / grade)^2 * (1 - 1e-12)
        for f in features
            flo, fhi = f.lo .- anchor, f.hi .- anchor
            d = max.(lo .- fhi, flo .- hi, 0.0)
            dist2 = sum(abs2, d)
            slack^2 < dist2 < limit2 || continue
            pieces = max(pieces, 2)
            # When the projection covers the panel, every child sees the same separation.
            # Equal cuts avoid overshooting a thin layer's spacing by nearly a factor of two.
            if all(k -> d[k] > slack || (flo[k] <= lo[k] + slack && hi[k] <= fhi[k] + slack), 1:3)
                pieces = max(pieces, ceil(Int, long / (grade * sqrt(dist2)) * (1 - 1e-12)))
            end
        end
    end
    if pieces > 1
        h = long / pieces
        for i in 0:pieces-1
            if Lu >= Lv
                _merged_refine!(out, normal, anchor, u, v, o .+ (i * h) .* u, h, Lv,
                                i == 0 ? ru : nothing, rv, gl, fid, features, grade, slack)
            else
                _merged_refine!(out, normal, anchor, u, v, o .+ (i * h) .* v, Lu, h,
                                ru, i == 0 ? rv : nothing, gl, fid, features, grade, slack)
            end
        end
        return
    end
    if ru === nothing && rv !== nothing
        push!(out, TensorPanel(normal, anchor, o, v, u, Lv, Lu, rv, gl, :edge, fid))
    else
        kind = ru === nothing ? :gl : rv === nothing ? :edge : :corner
        push!(out, TensorPanel(normal, anchor, o, u, v, Lu, Lv, something(ru, gl), something(rv, gl), kind, fid))
    end
    return nothing
end

const _MergedPanelGroup = Tuple{Vector{TensorPanel{Float64}}, TensorRule1D}

function _merged_panels(f, ax, grid, edges, vertices, features, rule, glk, nlev, grade, slack)
    groups = _MergedPanelGroup[]
    a, b = _merged_axes(ax)
    fid = 3 * (f.lo[ax] - 1) + ax
    normal = (f.boxes[1] > f.boxes[2] ? 1 : -1) .* _merged_unit(ax)
    xs = _merged_face_cuts(f, a, b, edges)
    for (x, X) in zip(xs, @view xs[2:end])
        # Perpendicular breaks only subdivide the strips they touch.
        strip = _MergedFace(Base.setindex(f.lo, x, a), Base.setindex(f.hi, X, a), f.boxes)
        ys = _merged_face_cuts(strip, b, a, edges)
        for (y, Y) in zip(ys, @view ys[2:end])
            pos(i, j) = ntuple(k -> k == a ? i : k == b ? j : f.lo[k], 3)
            function side(e, V, lower, upper)
                i, j = _merged_axes(e)
                segs = get(edges, (e, V[i], V[j]), nothing)
                segs === nothing && return nothing
                s = findfirst(q -> q.lo <= lower && upper <= q.hi, segs)
                return s === nothing ? nothing : rule(segs[s].q)
            end
            gv = (side(a, pos(x, y), x, X), side(a, pos(x, Y), x, X))
            gu = (side(b, pos(x, y), y, Y), side(b, pos(X, y), y, Y))
            corners = (pos(x, y), pos(X, y), pos(x, Y), pos(X, Y))
            corner = any(in(vertices), corners)
            split_u = corner || all(!isnothing, gu)
            split_v = corner || all(!isnothing, gv)
            L1, L2 = grid[a][X] - grid[a][x], grid[b][Y] - grid[b][y]
            for i in (split_u ? (1, 2) : (gu[2] === nothing ? (1,) : (2,))),
                j in (split_v ? (1, 2) : (gv[2] === nothing ? (1,) : (2,)))
                V = pos(i == 1 ? x : X, j == 1 ? y : Y)
                anchor = _merged_coord(grid, V)
                u, v = (3 - 2i) .* _merged_unit(a), (3 - 2j) .* _merged_unit(b)
                Lu, Lv = L1 / (split_u ? 2 : 1), L2 / (split_v ? 2 : 1)
                ru, rv = gu[i], gv[j]
                nl = V in vertices ? (nlev isa Integer ? Int(nlev) : Int(nlev(anchor, Lu, Lv))) : 0
                nl >= 0 || throw(ArgumentError("nlev at the vertex $anchor is $nl"))
                function emit(o, h, l, r, s, gl)
                    if isempty(groups) || last(groups)[2] !== gl
                        push!(groups, (TensorPanel{Float64}[], gl))
                    end
                    _merged_refine!(last(groups)[1], normal, anchor, u, v, o, h, l, r, s, gl, fid, features, grade, slack)
                end
                for k in 1:nl
                    Lu /= 2
                    Lv /= 2
                    gl = glk(k)
                    emit(Lu .* u, Lu, Lv, nothing, rv, gl)
                    emit(Lv .* v, Lu, Lv, ru, nothing, gl)
                    emit(Lu .* u .+ Lv .* v, Lu, Lv, nothing, nothing, gl)
                end
                emit((0.0, 0.0, 0.0), Lu, Lv, ru, rv, glk(max(1, nl)))
            end
        end
    end
    return groups
end

"""
    merged_dielectric_box3d_gcq(boxes, epses, eps_out = 1.0; nlev = 2, n_quad = 8,
                                tol = 1e-10, qmax = nothing, gmax = 20.0, grade = 1.0)

Mesh nonoverlapping axis-aligned boxes as a `MultiBoxGCQ`, using merged rectangles of constant
material pair on each plane. Quadrature, RHS refinement and target refinement keywords have the
same meanings as in [`multi_dielectric_box3d_gcq`](@ref).

After corner refinement, bisect panels until both sides are at most `grade` times the distance
to the nearest disjoint rectangle on another plane or junction edge or vertex on the same plane.
Features meeting the closed panel are excluded from the distance test. Set `grade = Inf` to
skip proximity refinement. Gauss–Legendre panels also obey `GL_MAX_ASPECT`.
"""
function merged_dielectric_box3d_gcq(boxes::AbstractVector, epses::AbstractVector{<:Real}, eps_out::Real = 1.0;
                                     nlev::Union{Integer, Function} = 2, n_quad = 8, tol::Real = 1e-10,
                                     qmax = nothing, gmax::Real = 20.0, grade::Real = 1.0,
                                     rhs = nothing, rhs_batch = nothing, rhs_atol::Real = 1e-10, max_depth::Int = 30,
                                     targets = nothing, target_tol::Real = 1e-10, target_eta::Real = 2.0,
                                     target_far::Symbol = :direction, target_depth::Int = 20,
                                     target_min_size::Real = 0.0, target_skin::Real = 0.0, integers::Bool = true)
    length(boxes) == length(epses) || throw(ArgumentError("boxes and epses must have equal length"))
    isempty(boxes) && throw(ArgumentError("no boxes"))
    isinf(eps_out) && throw(ArgumentError("eps_out must be finite"))
    grade > 0 || throw(ArgumentError("grade must be positive"))
    _check_gcq_far(target_far)
    epses = Float64.(collect(epses))
    eps_out = Float64(eps_out)
    mat(i) = i == 0 ? eps_out : epses[i]
    grid, ranges, scale = _merged_box_bounds(boxes)
    clusters, conductors = _merged_groups(ranges, epses)
    clusterof = Dict(b => c for (c, cl) in enumerate(clusters) for b in cl)
    slack = 16eps(Float64) * scale

    planes = Dict{_MergedPair, Vector{_MergedFace}}()
    for ax in 1:3, p in eachindex(grid[ax])
        below = findall(r -> last(r[ax]) + 1 == p, ranges)
        above = findall(r -> first(r[ax]) == p, ranges)
        faces = _merged_plane(ranges, mat, ax, p, below, above)
        isempty(faces) || (planes[(ax, p)] = faces)
    end
    edges, vertices = _merged_edges(ranges, mat)
    glcache = Dict{Int, TensorRule1D}()
    glk(k) = (n = n_quad isa Integer ? n_quad : n_quad(k); get!(() -> gl_tensor_rule(n), glcache, n))
    rules = Dict{Tuple, TensorRule1D}()
    quartets = Dict{NTuple{4, Float64}, TensorRule1D}()
    rule(q) = get!(() -> _merged_edge_rule!(rules, q; tol, qmax, gmax, integers), quartets, q)

    pending = Tuple{Int, _MergedPair, _MergedPanelGroup}[]
    plane_features = Dict{Int, Vector{_MergedFeature}}()
    refine_again = rhs !== nothing || rhs_batch !== nothing || targets !== nothing
    for (ax, p) in sort!(collect(keys(planes)))
        features = isfinite(grade) ? _merged_plane_features(grid, ax, p, planes, edges, vertices) : _MergedFeature[]
        refine_again && (plane_features[3 * (p - 1) + ax] = features)
        for f in planes[(ax, p)]
            groups = _merged_panels(f, ax, grid, edges, vertices, features, rule, glk, nlev, grade, slack)
            bi, bo = minmax(f.boxes...)
            for (ps, gl) in groups
                if rhs !== nothing && rhs_batch === nothing
                    ps = _gcq_rhs_refine(ps, rhs, Float64(rhs_atol), max_depth, gl, gl, gl)
                end
                push!(pending, (clusterof[bo], (bo, bi), (ps, gl)))
            end
        end
    end
    quads = [ps for (_, _, (ps, _)) in pending]
    if rhs_batch !== nothing
        quads = _gcq_rhs_refine_batched([(ps, gl, gl) for (_, _, (ps, gl)) in pending],
                                       rhs_batch, Float64(rhs_atol), max_depth)
    end
    if targets !== nothing
        quads = _gcq_target_refine([(ps, gl, gl) for (ps, (_, _, (_, gl))) in zip(quads, pending)], targets;
                                   quad_tol = target_tol, η_gcq = target_eta, gcq_far = target_far,
                                   max_depth = target_depth, min_size = target_min_size, skin = target_skin)
    end
    cpanels = [TensorPanel{Float64}[] for _ in clusters]
    cboxes = [_MergedPair[] for _ in clusters]
    for ((c, bio, (_, gl)), ps) in zip(pending, quads)
        np = length(cpanels[c])
        if refine_again && isfinite(grade)
            for q in ps
                ru, rv = is_gcq(q.ru) ? q.ru : nothing, is_gcq(q.rv) ? q.rv : nothing
                _merged_refine!(cpanels[c], q.normal, q.anchor, q.eu, q.ev, q.o, q.Lu, q.Lv, ru, rv, gl, q.plane,
                                plane_features[q.plane], grade, slack)
            end
        else
            append!(cpanels[c], refine_again ? _split_gl_aspect(ps) : ps)
        end
        append!(cboxes[c], fill(bio, length(cpanels[c]) - np))
    end
    panel_boxes = reduce(vcat, cboxes)
    interface = DielectricInterface(reduce(vcat, cpanels), [mat(bi) for (bi, _) in panel_boxes],
                                    [mat(bo) for (_, bo) in panel_boxes])
    offs = cumsum([0; [sum(num_points, ps; init = 0) for ps in cpanels]])
    bodies = [offs[c]+1:offs[c+1] for c in eachindex(clusters)]
    return MultiBoxGCQ(interface, bodies, clusters, epses, eps_out, grid, ranges, panel_boxes, conductors)
end
