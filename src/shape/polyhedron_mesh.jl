# Polyhedra from OBJ triangle meshes, meshed with CurvedPanels: GCQ edge panels, dyadic grading toward vertices.
#
# Each triangle (i, j, k) is split into three quadrilaterals, one per vertex: vertex, midpoint of one edge, centroid,
# midpoint of the other edge, as the bilinear patch Q(U, V) = c + U A + V B + U V C with the edges at V = 0 (side 3)
# and U = 0 (side 1) and seams to the centroid at U = 1 and V = 1. `CurvedGeometry` of these patches gives every
# half-edge its junction (sector angles, permittivities) and hence its density powers. Each quadrilateral is then
# split like a face quadrant of `single_dielectric_box3d_gcq`: 2×2 toward the vertex `nlev` times, the two children
# touching an edge are edge panels (weighted GCQ across, Gauss-Legendre along), the third is GL×GL, and the last
# vertex child is the corner panel: GCQ × GCQ (`corner = :gcq`, each direction the rule of the edge it is measured
# from, as in the cube) or GL × GL (`corner = :gl`), or two Duffy triangles (`corner = :vertex`).
# Offsets from a panel's anchor are formed from parameter differences of the
# bilinear map, so nodes near an edge keep their offsets to full relative precision.

"""
    read_obj(f; snap = Float64[]) -> (V, F)

Vertices (3 × nv) and triangles (3 × nf, 1-based) of an OBJ file. Coordinates within 1e-5 of ±x for x in `snap`
are replaced by ±x (OBJ files often carry irrational coordinates to six digits).
"""
function read_obj(f; snap = Float64[])
    V = Vector{Float64}[]; F = Vector{Int}[]
    for l in eachline(f)
        c = split(l)
        isempty(c) && continue
        if c[1] == "v"
            x = parse.(Float64, c[2:4])
            for s in snap, i in 1:3
                abs(abs(x[i]) - s) < 1e-5 && (x[i] = sign(x[i]) * s)
            end
            push!(V, x)
        elseif c[1] == "f"
            push!(F, [parse(Int, split(t, '/')[1]) for t in c[2:end]])
        end
    end
    all(length.(F) .== 3) || throw(ArgumentError("only triangles are supported"))
    return reduce(hcat, V), reduce(hcat, F)
end

"""
    orient_outward(V, F) -> (F, volume)

Check that the triangles `F` (3 × nf) form a closed, consistently oriented surface (every edge used once in each
direction) and orient them outward; returns the triangles and the enclosed volume.
"""
function orient_outward(V, F)
    E = Dict{Tuple{Int, Int}, Int}()
    for t in axes(F, 2), a in 1:3
        e = (F[a, t], F[mod1(a + 1, 3), t])
        E[e] = get(E, e, 0) + 1
    end
    for (e, n) in E
        n == 1 && get(E, reverse(e), 0) == 1 || throw(ArgumentError("edge $e: the surface is not closed and consistently oriented"))
    end
    vol = sum(dot(V[:, F[1, t]], cross(V[:, F[2, t]], V[:, F[3, t]])) for t in axes(F, 2)) / 6
    return vol > 0 ? (F, vol) : (F[[1, 3, 2], :], -vol)
end

"""
    polyhedron_patches(V, F; eps_in, eps_out = 1.0) -> (patches, quads)

Three `SurfacePatch`es per outward-oriented triangle (see the file header) and their `BilinearQuad`s.
"""
function polyhedron_patches(V, F; eps_in::Real, eps_out::Real = 1.0)
    quads = BilinearQuad[]
    for t in axes(F, 2), a in 1:3
        i, j, k = F[a, t], F[mod1(a + 1, 3), t], F[mod1(a + 2, 3), t]
        c = V[:, i]; m1 = (V[:, i] .+ V[:, j]) ./ 2; m2 = (V[:, i] .+ V[:, k]) ./ 2
        g = (V[:, i] .+ V[:, j] .+ V[:, k]) ./ 3
        A = m1 .- c; B = m2 .- c
        push!(quads, BilinearQuad(Tuple(c), Tuple(A), Tuple(B), Tuple(g .- c .- A .- B)))
    end
    # x_U × x_V ∝ (V_j - V_i) × (V_k - V_i): outward for an outward triangle
    patches = [SurfacePatch(q; eps_in, eps_out) for q in quads]
    return patches, quads
end

"""
    polyhedron_quad_rects(nlev) -> [(U0, U1, V0, V1, s)]

The panels of one quadrilateral of `polyhedron_patches` in its parameters, graded toward the vertex (0, 0): `s` = 3 an edge panel on V = 0,
1 on U = 0, 0 GL × GL, -1 the corner panel.
"""
function polyhedron_quad_rects(nlev::Int)
    rects = Tuple{Float64, Float64, Float64, Float64, Int}[]
    a = 1.0
    for _ in 1:nlev
        b = a / 2
        push!(rects, (b, a, 0.0, b, 3), (0.0, b, b, a, 1), (b, a, b, a, 0))
        a = b
    end
    push!(rects, (0.0, a, 0.0, a, -1))
    return rects
end

# The two halves of [0,a]². The collapsed side ρ = 0 and diagonal t = 1 have no curve id.
# At level zero the outer sides ρ = 1 are the patch seams U = 1 and V = 1.
function _vertex_triangle(q, e, d, radial, angular, edge, seam, gid, flip)
    tri = BilinearQuad(q.c, e, (0.0, 0.0, 0.0), d)
    lmap = _BilinearMap(tri, 0.0, 0.0, 1.0, 1.0, false, (0, edge, seam, 0), gid)
    return CurvedPanel(q.c, lmap, radial, angular; kind = :corner, flip,
                       dmap = (ρ, t) -> (e .+ t .* d, ρ .* d))
end

function _vertex_rules(g, quads, vertex_powers, vertex_floor; tol, qmax, grid_tol, ninterp, integers)
    auto = vertex_powers === nothing ? _vertex_density_powers(g, quads) : nothing
    positions = unique(q.c for q in quads)
    powers = auto === nothing ? vertex_powers : c -> auto[c]
    radial = _radial_rules(positions, powers, vertex_floor, nothing; tol, qmax, grid_tol, ninterp, integers)
    rules = Dict(zip(positions, radial))
    return rules
end

"""
    polyhedron_mesh(g, quads; nlev = 4, n_quad = 10, n_corner = n_quad, tol = 1e-10, gmax = 20.0, qmax = nothing,
                    edge = :gcq, corner = :gl, ninterp = 14, grid_tol = :auto, density_tol = nothing,
                    floor = 0.0, integers = true, edge_powers = nothing,
                    vertex_powers = nothing, vertex_floor = 1e-6)

Mesh the flat patches of [`polyhedron_patches`](@ref), grading each quadrilateral toward its vertex.
The edge panels use GCQ across each edge and Gauss–Legendre along it. With `edge = :gl` both directions
use Gauss–Legendre. The final corner square has side `2.0^(-nlev)` in patch coordinates.

- `corner = :gl` (default) uses `n_corner` Gauss–Legendre nodes in each direction.
- `corner = :gcq` uses the two edge rules on the square.
- `corner = :vertex` splits the square along its diagonal into two flat Duffy triangles. Each uses
  the adjacent edge rule in the angular direction and a radial GCQ rule with nodes at
  `ρ ≥ vertex_floor` on the unit interval. Both triangles are `:corner` panels.

For `:vertex`, `vertex_powers(c)` may supply the density powers `γ - 1` at the vertex position
`c::NTuple{3,Float64}`. The default `nothing` computes the non-integer potential exponents `0 < γ < 7`
of the tangent cone, including internal interfaces, different contrasts and bodies touching only
at the vertex. Congruent cones with matching interface contrasts share one calculation.
`gmax` applies to edges only.
With `edge_powers` the automatic search is not available (the geometry holds no complex permittivity): supply `vertex_powers`.

`qmax` cuts every real GCQ rule's family at this largest exponent (`edge_gcq_rule`; the cut-off Q of arXiv:2612.32916,
which takes `qmax = 12` for its results), the radial rules of `:vertex` included, with the junction powers computed up
to at least `qmax + 2`; `nothing` keeps 20 integer shifts of each power up to `gmax`, a larger family with a few more
nodes. `integers = false` leaves the integer family out of the GCQ rules ([`edge_gcq_rule`](@ref)).
`ninterp` is the GCQ rules' interpolation points per fine segment (`edge_gcq_rule`; the nodes are unchanged);
`grid_tol` (default `:auto`: `tol`, the fine grid resolves the family to `tol`, study 73; `density_tol / 10` with
`density_tol`; `nothing` the bare dyadic grid, `edge_gcq_rule`) and `density_tol` set the component-resolved training
and the certified rank for edge rules. `floor` keeps the edge nodes at s ≥ floor (`edge_gcq_rule`; these change the rules' nodes, hence the unknowns). Returns
(interface, rules, powers): the `DielectricInterface` of `CurvedPanel`s, the GCQ rule of every edge curve and
the density powers of every curve (rules are shared between curves of equal powers).

For each non-smooth curve, `edge_powers(curve)` may return a vector of density powers for
[`complex_edge_gcq_rule`](@ref) or `nothing` to keep the real junction rule. The mesh keywords
`gmax` and `qmax` apply only to real junction rules. For supplied powers the complex builder
keeps shifts 0 through 20. Its own `qmax` only filters those shifts by real part, while
`edge_gcq_rule` generates as many shifts as needed to reach the cut-off.

The complex builder uses a positive `floor` (default 1e-9) and a separate cache keyed by the real and imaginary power
vectors rounded to 12 digits. Both caches appear in `rules`. The hook requires GCQ edges,
`ninterp = 14` and no `density_tol`. Only two-sector junctions support complex powers.
"""
function polyhedron_mesh(g::CurvedGeometry, quads; nlev::Int = 4, n_quad::Int = 10, n_corner::Int = n_quad,
                         tol::Real = 1e-10, gmax::Real = 20.0, qmax::Union{Nothing, Real} = nothing,
                         edge::Symbol = :gcq, corner::Symbol = :gl,
                         ninterp::Int = 14, grid_tol::Union{Nothing, Real, Symbol} = :auto,
                         density_tol::Union{Nothing, Real} = nothing, floor::Real = 0.0, integers::Bool = true,
                         edge_powers = nothing, vertex_powers = nothing, vertex_floor::Real = 1e-6)
    corner in (:gcq, :gl, :vertex) || throw(ArgumentError("corner must be :gcq, :gl or :vertex"))
    corner == :vertex && edge_powers !== nothing && vertex_powers === nothing &&
        throw(ArgumentError("corner = :vertex with edge_powers needs vertex_powers"))
    qmax === nothing || (gmax = max(gmax, qmax + 2))         # every power up to qmax, not only shifts of the lower ones
    if edge_powers !== nothing
        edge == :gcq || throw(ArgumentError("edge_powers requires edge = :gcq"))
        density_tol === nothing || throw(ArgumentError("edge_powers does not support density_tol"))
        ninterp == 14 || throw(ArgumentError("edge_powers requires ninterp = 14"))
    end
    powers = map(g.curves) do c
        c.smooth && return Float64[]
        p = edge_powers === nothing ? nothing : edge_powers(c)
        p === nothing && return _junction_density_powers(c.angles, c.eps; gmax)
        length(c.angles) == 2 || throw(ArgumentError("complex edge powers require a two-sector junction"))
        p isa AbstractVector{<:Number} || throw(ArgumentError("edge_powers must return a numeric vector or nothing"))
        return Vector{ComplexF64}(p)
    end
    rgl = gl_tensor_rule(n_quad); rcorner = gl_tensor_rule(n_corner)
    cache = Dict{Vector{Float64}, TensorRule1D}()
    complex_cache = Dict{Tuple{Vector{Float64}, Vector{Float64}}, TensorRule1D}()
    grid_tol === :auto && (grid_tol = density_tol === nothing ? Float64(tol) : nothing)
    grid_tol isa Symbol && throw(ArgumentError("grid_tol must be a positive number, nothing or :auto, got :$grid_tol"))
    if corner == :vertex
        radial = _vertex_rules(g, quads, vertex_powers, vertex_floor; tol, qmax, grid_tol, ninterp, integers)
    end
    function rule(i)
        (edge == :gl || (corner == :vertex && g.curves[i].smooth)) && return rgl
        p = powers[i]
        if p isa Vector{ComplexF64}
            key = (round.(real.(p); digits = 12), round.(imag.(p); digits = 12))
            return get!(complex_cache, key) do
                gcq_tensor_rule(complex_edge_gcq_rule(p; tol, grid_tol, floor = floor > 0 ? floor : 1e-9, integers))
            end
        end
        return get!(cache, round.(p; digits = 9)) do
            gcq_tensor_rule(edge_gcq_rule(p; tol, qmax, ninterp, grid_tol, density_tol, floor, integers))
        end
    end
    gid = objectid(g)
    panels = CurvedPanel[]; ein = Float64[]; eout = Float64[]
    for (k, P) in enumerate(g.patches)
        q = quads[k]
        sc = g.side_curve[:, k]
        g.curves[sc[1]].smooth || g.curves[sc[3]].smooth ||
            (g.curves[sc[2]].smooth && g.curves[sc[4]].smooth) ||
            throw(ArgumentError("patch $k: expected edges at U = 0, V = 0 and seams at U = 1, V = 1"))
        for (U0, U1, V0, V1, s) in polyhedron_quad_rects(nlev)
            dU = U1 - U0; dV = V1 - V0
            # the geometry's curves on the sub-rectangle's sides (0: inside the patch); side_curve's rows are the patch
            # sides U = 0, U = 1, V = 0, V = 1 (_side_uv's order)
            sU0 = U0 == 0 ? sc[1] : 0; sU1 = U1 == 1 ? sc[2] : 0; sV0 = V0 == 0 ? sc[3] : 0; sV1 = V1 == 1 ? sc[4] : 0
            xU(V) = q.A .+ V .* q.C; xV(U) = q.B .+ U .* q.C
            if s == 3            # edge V = 0 at the panel's u = 0: U = U0 + v dU, V = u dV
                anchor = q(U0, 0.0)
                lmap = _BilinearMap(q, U0, 0.0, dU, dV, true, (sV0, sU0, sV1, sU1), gid)
                dmap = (u, v) -> (dV .* xV(U0 + v * dU), dU .* xU(u * dV))
                ru, rv, kind, flip = rule(sc[3]), rgl, :edge, true
            elseif s == 1        # edge U = 0 at the panel's u = 0: U = u dU, V = V0 + v dV
                anchor = q(0.0, V0)
                lmap = _BilinearMap(q, 0.0, V0, dU, dV, false, (sU0, sV0, sU1, sV1), gid)
                dmap = (u, v) -> (dU .* xU(V0 + v * dV), dV .* xV(u * dU))
                ru, rv, kind, flip = rule(sc[1]), rgl, :edge, false
            elseif s == -1 && corner == :vertex
                a = U1
                r = radial[q.c]
                p = _vertex_triangle(q, a .* q.A, a .* xV(a), r, rule(sc[3]), sV0, sU1, gid, false)
                t = _vertex_triangle(q, a .* q.B, a .* xU(a), r, rule(sc[1]), sU0, sV1, gid, true)
                push!(panels, p, t)
                push!(ein, P.eps_in, P.eps_in); push!(eout, P.eps_out, P.eps_out)
                continue
            else                 # GL × GL (s = -1: the corner panel at the vertex)
                anchor = q(U0, V0)
                lmap = _BilinearMap(q, U0, V0, dU, dV, false, (sU0, sV0, sU1, sV1), gid)
                dmap = (u, v) -> (dU .* xU(V0 + v * dV), dV .* xV(U0 + u * dU))
                if s == -1 && corner == :gcq && edge == :gcq
                    # u is measured from the edge U = 0, v from the edge V = 0
                    ru, rv, kind, flip = rule(sc[1]), rule(sc[3]), :corner, false
                else
                    r = s == -1 ? rcorner : rgl
                    ru, rv, kind, flip = r, r, :gl, false
                end
            end
            edge == :gl && (kind = :gl)
            push!(panels, CurvedPanel(anchor, lmap, ru, rv; kind, flip, dmap))
            push!(ein, P.eps_in); push!(eout, P.eps_out)
        end
    end
    itf = DielectricInterface{CurvedPanel, Float64}(panels, ein, eout)
    rules = isempty(complex_cache) ? cache : isempty(cache) ? complex_cache : merge(cache, complex_cache)
    return itf, rules, powers
end
