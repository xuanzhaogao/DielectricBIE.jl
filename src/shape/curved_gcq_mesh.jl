# Meshing a `CurvedGeometry` with `CurvedPanel`s, graded toward its edges.
#
# Each patch's parameter square is split into a tensor grid: dyadically toward every side on a graded curve
# (an edge, by default every curve that is not a smooth seam), uniformly otherwise. A panel touching a graded
# curve is re-parametrized so that the curve is at its u = 0 and gets the weighted GCQ rule of that curve's
# junction across it (Gauss-Legendre along it). Panel points are stored as offsets from an anchor on the
# curve: along the curve by a plain difference (the same for every node on a line across it), across it as
# a path integral of the map's derivative (16-point Gauss-Legendre), so a map written in plain absolute
# coordinates still gives the offsets of nodes 1e-12 from the curve to full relative precision. Tangents come
# from the map's derivatives by the chain rule.
#
# Gauss-Legendre × Gauss-Legendre panels (those touching no graded curve, and with `edge = :gl` also those touching
# one) are cut along their longer physical direction until their aspect ratio is ≤ GL_MAX_ASPECT (`_gl_aspect_rects`);
# a piece touching the curve is again re-parametrized with the curve at its u = 0. GCQ panels are never cut.

const _OFFSET_GL = gausslegendre(16)

# d/dx f(x) for f returning three numbers (a patch map along a line), as a 3-tuple: ForwardDiff.derivative's own tag
# and seed, without collecting f(x) into an array (the panels' lmap and dmap allocate nothing and are type-stable)
@inline function _map_derivative(f::F, x::R) where {F, R <: Real}
    T = typeof(ForwardDiff.Tag(f, R))
    y = f(ForwardDiff.Dual{T}(x, one(x)))
    return (ForwardDiff.extract_derivative(T, y[1]), ForwardDiff.extract_derivative(T, y[2]),
            ForwardDiff.extract_derivative(T, y[3]))
end

# map(b) - map(a) along the straight parameter segment a -> b, as ∫ d/ds map(a + s (b - a)) ds
function _segment_offset(f::F, a, b) where F
    return _step_offset(f, a, b[1] - a[1], b[2] - a[2])
end

function _step_offset(f::F, a, du, dv) where F
    t, w = _OFFSET_GL
    acc = zero(du + dv) .* (1, 1, 1)
    (iszero(du) && iszero(dv)) && return acc
    for (ti, wi) in zip(t, w)
        s = (1 + ti) / 2
        g = _map_derivative(τ -> f(a[1] + τ * du, a[2] + τ * dv), s)
        acc = acc .+ (wi / 2) .* g
    end
    return acc
end

# the side of the patch on a graded curve (gs[s]) that the parameter rectangle [U0, U1] × [V0, V1] touches, 0 if none
_touched_side(gs, U0, U1, V0, V1) =
    gs[1] && U0 == 0 ? 1 : gs[2] && U1 == 1 ? 2 : gs[3] && V0 == 0 ? 3 : gs[4] && V1 == 1 ? 4 : 0

# breakpoints of [0, 1]: dyadic toward a graded end (the edge interval [0, 2^-nlev]), uniform without one. With
# across = a > 1 a graded direction is first split into a equal panels and the end ones graded (nlev = 0: uniform)
function _graded_breaks(lo::Bool, hi::Bool, nlev::Int, m::Int, across::Int = 1)
    (lo || hi) || return collect(range(0.0, 1.0, length = m + 1))
    if across == 1
        lo && hi && return vcat(0.0, [2.0^-k for k in nlev:-1:2], 0.5, [1 - 2.0^-k for k in 2:nlev], 1.0)
        lo && return vcat(0.0, [2.0^-k for k in nlev:-1:1], 1.0)
        return 1 .- reverse(_graded_breaks(true, false, nlev, m))
    end
    h = 1 / across
    b = collect(range(0.0, 1.0, length = across + 1))
    lo && (b = vcat(b, [h * 2.0^-k for k in 1:nlev]))
    hi && (b = vcat(b, [1 - h * 2.0^-k for k in 1:nlev]))
    return sort(unique(b))
end

# A ray is given by its parameter origin and unit-radius step, both functions
# of t. Keep the step separate even at the upper endpoints (1 - ρ rounds).
function _ray_panel(P, anchor, ray, radial, angular, reverse)
    f = P.map
    pa = (ρ, t) -> begin
        a, d = ray(t)
        a .+ ρ .* d
    end
    lmap = (ρ, t) -> begin
        a, d = ray(t)
        _step_offset(f, a, ρ * d[1], ρ * d[2])
    end
    dmap = (ρ, t) -> (_map_derivative(r -> f(pa(r, t)...), ρ),
                      _map_derivative(s -> f(pa(ρ, s)...), t))
    return CurvedPanel(anchor, lmap, radial, angular; kind = :corner, flip = P.flip ⊻ reverse, dmap), pa
end

function _corner_panels(P, c, radial, uedge, vedge, su, sv, dU, dV)
    a = (su == 1 ? 0.0 : 1.0, sv == 3 ? 0.0 : 1.0)
    du, dv = su == 1 ? dU : -dU, sv == 3 ? dV : -dV
    return (_ray_panel(P, c, t -> (a, (du, t * dv)), radial, vedge, du * dv < 0),
            _ray_panel(P, c, t -> (a, (t * du, dv)), radial, uedge, du * dv > 0))
end

# A collapsed patch side already supplies the Duffy map. Orient its angular
# interval away from the edge when a graded meridian ends at the vertex.
function _pole_panel(P, c, radial, angular, s, e, rect)
    U0, U1, V0, V1 = rect
    across_u = s <= 2
    a, b, h = across_u ? (V0, V1, U1 - U0) : (U0, U1, V1 - V0)
    if e == 2 || e == 4
        a, b = b, a
    end
    r, dr = isodd(s) ? (0.0, h) : (1.0, -h)
    ray = across_u ? (t -> ((r, a + t * (b - a)), (dr, 0.0))) :
                     (t -> ((a + t * (b - a), r), (0.0, dr)))
    return _ray_panel(P, c, ray, radial, angular, (dr * (b - a) < 0) ⊻ !across_u)
end

# Equal families share a rule even when supplied by a callback. For an
# empty family the curved mesher uses GL, the flat mesher a smooth GCQ.
function _radial_rules(positions, powers, vertex_floor, rgl; kwargs...)
    0 <= vertex_floor < 1 || throw(ArgumentError("vertex_floor must be in [0, 1)"))
    cache = Dict{Vector{Float64}, TensorRule1D}()
    radial = TensorRule1D[]
    for c in positions
        p = collect(Float64, powers(c))
        rule = get!(cache, p) do
            isempty(p) && rgl !== nothing && return rgl
            gcq_tensor_rule(edge_gcq_rule(isempty(p) ? [0.0] : p; floor = vertex_floor, kwargs...))
        end
        push!(radial, rule)
    end
    return radial
end

# Index the vertices by patch side or corner.
function _curved_vertex_rules(g, vertex_powers, vertex_floor, rgl; tol, qmax, integers)
    auto = vertex_powers === nothing ? _vertex_density_powers(g) : nothing
    powers = auto === nothing ? vertex_powers : c -> auto[c]
    radial = _radial_rules((v.position for v in g.vertices), powers, vertex_floor, rgl;
                           tol, qmax, integers, grid_tol = tol)
    corners = zeros(Int, 2, 2, length(g.patches))
    poles = zeros(Int, 4, length(g.patches))
    for (i, v) in enumerate(g.vertices)
        for (k, su, sv) in v.corners
            corners[su, sv - 2, k] = i
        end
        for (k, s) in v.sides
            poles[s, k] = i
        end
    end
    return corners, poles, radial
end

"""
    CurvedMesh

Result of `curved_gcq_mesh`: the `interface` (`CurvedPanel`s, permittivities from the patches), the
`geometry`, which curves are `graded` and their density `powers`, the node `ranges` of every patch, and for
every panel its patch (`panel_patch`) and its parameter map (u, v) -> (U, V) into the patch (`panel_param`).
"""
struct CurvedMesh
    interface::DielectricInterface{CurvedPanel, Float64}
    geometry::CurvedGeometry
    graded::Vector{Bool}
    powers::Vector{Vector{Float64}}
    ranges::Vector{UnitRange{Int}}
    panel_patch::Vector{Int}
    panel_param::Vector{Any}
end

Base.show(io::IO, m::CurvedMesh) =
    print(io, "CurvedMesh with $(length(m.interface.panels)) panels, $(num_points(m.interface)) nodes, ",
          "$(count(m.graded)) graded curves")

num_points(m::CurvedMesh) = num_points(m.interface)

"""
    curved_gcq_mesh(geometry; nlev = 4, n_quad = 16, m = 2, across = 1, tol = 1e-10, qmax = nothing, gmax = 20.0,
                    edge = :gcq, edge_rule = nothing, grade = c -> !c.smooth, integers = true,
                    vertex_powers = nothing, vertex_floor = 1e-6) -> CurvedMesh

Mesh the patches of a `CurvedGeometry`. A curve `c` (a `CurveJunction`) is graded when `grade(c)`: the
patch sides on it get `nlev` dyadic levels, and the panels touching it the weighted GCQ rule of its junction
across it (`edge_gcq_rule(powers; tol, qmax, integers)`, powers up to `gmax` from the sector angles and
permittivities) and `n_quad`-point Gauss-Legendre along it; `edge = :gl` puts Gauss-Legendre there too (an
h-graded reference). Directions without a graded side get `m` equal panels; across a graded curve the patch is
first split into `across` equal panels, the `nlev` levels then grade the one at the curve (`nlev = 0`, `across = a`:
uniform panels of width 1/a, the GCQ rule on the one at the curve, for h-refinement studies). Gauss-Legendre ×
Gauss-Legendre panels are then cut along their longer side (mean chords) until their aspect ratio is ≤ `GL_MAX_ASPECT`
(GCQ panels are not). The default is `n_quad = 16`. `edge_rule` replaces the
junction's own rule on every graded curve: an `EdgeGCQRule`, or a function of the curve's `CurveJunction` returning one
(needed for edges of varying angle, e.g. `universal_gcq_rule(pmin)` with pmin the smallest power along the edge).

With `vertex_powers = nothing` the spherical Mellin pencil of each tangent cone gives the noninteger
potential exponents 0 < γ < 7. Smooth seams are merged, including on closed cones. Congruent cones
share a calculation. The radial family uses γ - 1 and, by default, integer powers. A smooth pole
uses ordinary Gauss-Legendre. To override the search, supply `vertex_powers(position)` returning a
vector of density powers γ - 1 (empty for Gauss-Legendre). Close roots and roots near integer poles
can be missed. Accuracy for constant edge angles does not extend to varying angles. Grazing targets
can lose relative accuracy in individual adjoint double-layer rows.

Both parameter directions grade toward each incident corner, including at smooth seams. Its final rectangle
becomes two Duffy triangles with radial GCQ nodes at ρ ≥ `vertex_floor`. At a collapsed side the patch
already has polar coordinates and the first strip takes that radial rule. These `:corner` panels use
the adjacent edge rule in the angular direction, or Gauss-Legendre at a smooth seam.
"""
function curved_gcq_mesh(g::CurvedGeometry; nlev::Int = 4, n_quad::Int = 16, m::Int = 2, across::Int = 1, tol::Real = 1e-10,
                         qmax::Union{Nothing, Real} = nothing, gmax::Real = 20.0, edge::Symbol = :gcq,
                         edge_rule = nothing, grade = c -> !c.smooth, integers::Bool = true,
                         vertex_powers = nothing, vertex_floor::Real = 1e-6)
    edge in (:gcq, :gl) || throw(ArgumentError("edge must be :gcq or :gl"))
    across >= 1 || throw(ArgumentError("across must be at least 1"))
    graded = Bool[grade(c) for c in g.curves]
    powers = [graded[i] ? _junction_density_powers(c.angles, c.eps; gmax) : Float64[] for (i, c) in enumerate(g.curves)]
    rgl = gl_tensor_rule(n_quad)
    corners, poles, radial = _curved_vertex_rules(g, vertex_powers, vertex_floor, rgl; tol, qmax, integers)
    rules = Dict{Int, TensorRule1D}()
    given = edge_rule isa EdgeGCQRule ? gcq_tensor_rule(edge_rule) : nothing
    rule(i) = get!(rules, i) do
        edge == :gl ? rgl : given !== nothing ? given : edge_rule !== nothing ? gcq_tensor_rule(edge_rule(g.curves[i])) :
            gcq_tensor_rule(qmax === nothing ? edge_gcq_rule(powers[i]; tol, integers) : edge_gcq_rule(powers[i]; tol, qmax, integers))
    end
    panels = CurvedPanel[]; ein = Float64[]; eout = Float64[]; ranges = UnitRange{Int}[]
    ppatch = Int[]; pparam = Any[]
    n0 = 0
    for (k, P) in enumerate(g.patches)
        sc = g.side_curve[:, k]
        gs = [i != 0 && graded[i] for i in sc]
        patch_corners = corners[:, :, k]
        bs = gs .| (poles[:, k] .!= 0)
        for j in 1:2, i in 1:2
            patch_corners[i, j] == 0 && continue
            bs[i] = bs[j + 2] = true
        end
        Ub = _graded_breaks(bs[1], bs[2], nlev, m, across)
        Vb = _graded_breaks(bs[3], bs[4], nlev, m, across)
        angular(s) = s != 0 && gs[s] ? rule(sc[s]) : rgl
        function add_panel(p, pa)
            push!(panels, p)
            push!(ein, P.eps_in); push!(eout, P.eps_out); push!(ppatch, k); push!(pparam, pa)
        end
        f = P.map
        # the panels' parameter rectangles; the GL×GL ones (no graded side, or edge = :gl) cut to the aspect limit
        rects = NTuple{4, Float64}[]
        for (U0, U1) in zip(Ub[1:end-1], Ub[2:end]), (V0, V1) in zip(Vb[1:end-1], Vb[2:end])
            su = U0 == 0 && bs[1] ? 1 : U1 == 1 && bs[2] ? 2 : 0
            sv = V0 == 0 && bs[3] ? 3 : V1 == 1 && bs[4] ? 4 : 0
            corner = su != 0 && sv != 0 ? patch_corners[su, sv - 2] : 0
            pole = su != 0 && poles[su, k] != 0 ? su : sv != 0 && poles[sv, k] != 0 ? sv : 0
            if corner != 0
                c = g.vertices[corner].position
                for (p, pa) in _corner_panels(P, c, radial[corner], angular(su), angular(sv), su, sv, U1 - U0, V1 - V0)
                    add_panel(p, pa)
                end
            elseif pole != 0
                i = poles[pole, k]
                e = pole == su ? sv : su
                add_panel(_pole_panel(P, g.vertices[i].position, radial[i], angular(e), pole, e, (U0, U1, V0, V1))...)
            elseif su != 0 && sv != 0 && gs[su] && gs[sv]
                throw(ArgumentError("patch $k has adjacent graded curves without a vertex"))
            elseif edge == :gl || _touched_side(gs, U0, U1, V0, V1) == 0
                _gl_aspect_rects(f, U0, U1, V0, V1; out = rects)
            else
                push!(rects, (U0, U1, V0, V1))
            end
        end
        for (U0, U1, V0, V1) in rects
            dU = U1 - U0; dV = V1 - V0
            # the side on a graded curve this panel touches (if any) goes to the panel's u = 0
            s = _touched_side(gs, U0, U1, V0, V1)
            pa, A, along_v, sgn = s == 1 ? (((u, v) -> (U0 + u * dU, V0 + v * dV)), (0.0, V0), true, 1) :
                                  s == 2 ? (((u, v) -> (1 - u * dU, V0 + v * dV)), (1.0, V0), true, -1) :
                                  s == 3 ? (((u, v) -> (U0 + v * dU, u * dV)), (U0, 0.0), false, -1) :
                                  s == 4 ? (((u, v) -> (U0 + v * dU, 1 - u * dV)), (U0, 1.0), false, 1) :
                                           (((u, v) -> (U0 + u * dU, V0 + v * dV)), (U0, V0), true, 1)
            anchor = NTuple{3, Float64}(f(A...))
            lmap = s == 0 ? ((u, v) -> f(pa(u, v)...) .- anchor) : (u, v) -> begin
                U, V = pa(u, v)
                C = along_v ? (A[1], V) : (U, A[2])           # along the curve, then across it
                (f(C...) .- anchor) .+ _segment_offset(f, C, (U, V))
            end
            # tangents of the panel from the patch map's (x_U, x_V), by the chain rule through pa
            cu, cv = s == 1 || s == 0 ? ((dU, 0.0), (0.0, dV)) : s == 2 ? ((-dU, 0.0), (0.0, dV)) :
                     s == 3 ? ((0.0, dV), (dU, 0.0)) : ((0.0, -dV), (dU, 0.0))
            dmap = (u, v) -> begin
                U, V = pa(u, v)
                XU = _map_derivative(t -> f(t, V), U); XV = _map_derivative(t -> f(U, t), V)
                (cu[1] .* XU .+ cu[2] .* XV, cv[1] .* XU .+ cv[2] .* XV)
            end
            ru = s == 0 ? rgl : rule(g.side_curve[s, k])
            kind = s != 0 && edge == :gcq ? :edge : :gl
            add_panel(CurvedPanel(anchor, lmap, ru, rgl; kind, flip = P.flip ⊻ (sgn < 0), dmap), pa)
        end
        n1 = sum(num_points, panels; init = 0)
        push!(ranges, n0+1:n1); n0 = n1
    end
    itf = DielectricInterface{CurvedPanel, Float64}(panels, ein, eout)
    return CurvedMesh(itf, g, graded, powers, ranges, ppatch, pparam)
end
