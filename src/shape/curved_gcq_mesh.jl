# Meshing a `CurvedGeometry` with `CurvedPanel`s, graded toward its edges.
#
# Each patch's parameter square is split into a tensor grid: dyadically toward every side on a graded curve
# (an edge, by default every curve that is not a smooth seam), uniformly otherwise. A panel touching a graded
# curve has that curve at u = 0 and gets the weighted GCQ rule of its junction. Positions are offsets from an
# anchor on the curve. Lifted charts subtract that anchor before returning a Float64 offset, preserving the
# tiny across-seam differences and the geometry used by exact and surrogate quadrature. For Float64-only
# patches, check the segment rule against the patch before using it to preserve small local offsets.
#
# Gauss-Legendre × Gauss-Legendre panels (those touching no graded curve, and with `edge = :gl` also those touching
# one) are cut along their longer physical direction until their aspect ratio is ≤ GL_MAX_ASPECT (`_gl_aspect_rects`);
# a piece touching the curve is again re-parametrized with the curve at its u = 0. GCQ panels are never cut.

const _OFFSET_GL = gausslegendre(16)

# d/dx f(x) for f returning three numbers (a patch map along a line), as a 3-tuple: ForwardDiff.derivative's own tag
# and seed, without collecting f(x) into an array.
@inline function _map_derivative(f::F, x::R) where {F, R <: Real}
    T = typeof(ForwardDiff.Tag(f, R))
    y = f(ForwardDiff.Dual{T}(x, one(x)))
    return (ForwardDiff.extract_derivative(T, y[1]), ForwardDiff.extract_derivative(T, y[2]),
            ForwardDiff.extract_derivative(T, y[3]))
end

# Keep the original patch available to tangent and position consumers.
struct _CurvedGradedLocalMap{F,P,L}
    patch::F
    parameter::P
    edge_origin::NTuple{2,Float64}
    anchor::NTuple{3,Float64}
    along_v::Bool
    lift::Val{L}
end

function _CurvedGradedLocalMap(patch,parameter,origin,anchor,along_v)
    uv = (0.375,0.625)
    lift = if _graded_lifted_point(patch,parameter,_DD,uv) !== nothing
        Val(:dd)
    elseif _graded_lifted_point(patch,parameter,BigFloat,uv) !== nothing
        Val(:big)
    else
        Val(:float)
    end
    return _CurvedGradedLocalMap(patch,parameter,origin,anchor,along_v,lift)
end

@inline function _graded_lifted_point(patch,parameter,::Type{T},uv) where T
    y = try
        patch(parameter(T(uv[1]),T(uv[2]))...)
    catch err
        _surrogate_chart_error(err) || rethrow()
        nothing
    end
    return y !== nothing && any(x -> x isa T,y) && all(isfinite,y) ? y : nothing
end

@inline function (map::_CurvedGradedLocalMap)(u,v)
    return map.patch(map.parameter(u,v)...) .- map.anchor
end

@inline function (map::_CurvedGradedLocalMap)(u::Union{Float64,Int},v::Union{Float64,Int})
    return _graded_float_offset(map,(Float64(u),Float64(v)),map.lift)
end

@inline function _graded_float_offset(map,uv,::Val{:dd})
    y = _graded_lifted_point(map.patch,map.parameter,_DD,uv)
    if y !== nothing
        local_point = Float64.(y .- map.anchor)
        scale = max(maximum(abs,map.anchor),maximum(x -> abs(Float64(x)),y))
        # Reserve the low word when the offset is small relative to the
        # absolute patch coordinates.
        maximum(abs,local_point) > 16eps(Float64)*scale && return local_point
    end
    return _graded_float_offset(map,uv,Val(:big))
end

@inline function _graded_float_offset(map,uv,::Val{:big})
    y = _graded_lifted_point(map.patch,map.parameter,BigFloat,uv)
    if y !== nothing
        return Float64.(y .- map.anchor)
    end
    return _graded_float_offset(map,uv,Val(:float))
end

function _graded_float_offset(map,uv,::Val{:float})
    U,V = map.parameter(uv...)
    A = map.edge_origin
    a,b = map.along_v ? (A[1],V) : (U,A[2])
    du,dv = U-a,V-b
    origin = map.patch(a,b) .- map.anchor
    offset = (0.0,0.0,0.0)
    if !iszero(du) || !iszero(dv)
        for (t,w) in zip(_OFFSET_GL...)
            s = (1+t)/2
            derivative = _map_derivative(τ -> map.patch(a+τ*du,b+τ*dv),s)
            offset = offset .+ (w/2).*derivative
        end
    end
    local_point = origin .+ offset
    y = map.patch(U,V)
    direct = y .- map.anchor
    # Keep small across-seam offsets when the segment agrees with the
    # chart at the resolution of its absolute coordinates.
    scale = max(maximum(abs,map.anchor),maximum(abs,y))
    return maximum(abs,local_point .- direct) <= 8eps(Float64)*scale ? local_point : direct
end

# A patch's chord and all its tangents lie in the same plane. The
# Float64-only segment rule preserves that plane after the anchor shift.
_curved_gl_chart_is_planar(map::_CurvedGradedLocalMap,fit=nothing) = _curved_gl_chart_is_planar(map.patch,fit)

_curved_gl_self_direct_lift(map::_CurvedGradedLocalMap) = (u,v) -> map.patch(map.parameter(u,v)...)

include("curved_chart_precision.jl")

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
                    edge = :gcq, edge_rule = nothing, grade = c -> !c.smooth, integers = true) -> CurvedMesh

Mesh the patches of a `CurvedGeometry`. A curve `c` (a `CurveJunction`) is graded when `grade(c)`: the
patch sides on it get `nlev` dyadic levels, and the panels touching it the weighted GCQ rule of its junction
across it (`edge_gcq_rule(powers; tol, qmax, integers)`, powers up to `gmax` from the sector angles and
permittivities) and `n_quad`-point Gauss-Legendre along it; `edge = :gl` puts Gauss-Legendre there too (an
h-graded reference). Directions without a graded side get `m` equal panels; across a graded curve the patch is
first split into `across` equal panels, the `nlev` levels then grade the one at the curve (`nlev = 0`, `across = a`:
uniform panels of width 1/a, the GCQ rule on the one at the curve, for h-refinement studies). Gauss-Legendre ×
Gauss-Legendre panels are then cut along their longer side (mean chords) until their aspect ratio is ≤ `GL_MAX_ASPECT`
(GCQ panels are not); `n_quad = 16`, an SCTL order, by default. `edge_rule` replaces the
junction's own rule on every graded curve: an `EdgeGCQRule`, or a function of the curve's `CurveJunction` returning one
(needed for edges of varying angle, e.g. `universal_gcq_rule(pmin)` with pmin the smallest power along the edge). Vertices,
where graded curves meet, are not supported yet: graded curves on two adjacent sides of a patch throw an `ArgumentError`.
"""
function curved_gcq_mesh(g::CurvedGeometry; nlev::Int = 4, n_quad::Int = 16, m::Int = 2, across::Int = 1, tol::Real = 1e-10,
                         qmax::Union{Nothing, Real} = nothing, gmax::Real = 20.0, edge::Symbol = :gcq,
                         edge_rule = nothing, grade = c -> !c.smooth, integers::Bool = true)
    edge in (:gcq, :gl) || throw(ArgumentError("edge must be :gcq or :gl"))
    across >= 1 || throw(ArgumentError("across must be at least 1"))
    graded = Bool[grade(c) for c in g.curves]
    powers = [graded[i] ? _junction_density_powers(c.angles, c.eps; gmax) : Float64[] for (i, c) in enumerate(g.curves)]
    rgl = gl_tensor_rule(n_quad)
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
        gs = [graded[g.side_curve[s, k]] for s in 1:4]
        (gs[1] || gs[2]) && (gs[3] || gs[4]) &&
            throw(ArgumentError("patch $k has graded curves on adjacent sides (a vertex): not supported yet"))
        Ub = _graded_breaks(gs[1], gs[2], nlev, m, across); Vb = _graded_breaks(gs[3], gs[4], nlev, m, across)
        f = P.map
        # the panels' parameter rectangles; the GL×GL ones (no graded side, or edge = :gl) cut to the aspect limit
        rects = NTuple{4, Float64}[]
        for (U0, U1) in zip(Ub[1:end-1], Ub[2:end]), (V0, V1) in zip(Vb[1:end-1], Vb[2:end])
            if edge == :gl || _touched_side(gs, U0, U1, V0, V1) == 0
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
            lmap = s == 0 ? ((u, v) -> f(pa(u, v)...) .- anchor) :
                           _CurvedGradedLocalMap(f,pa,A,anchor,along_v)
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
            push!(panels, CurvedPanel(anchor, lmap, ru, rgl; kind, flip = P.flip ⊻ (sgn < 0), dmap))
            push!(ein, P.eps_in); push!(eout, P.eps_out); push!(ppatch, k); push!(pparam, pa)
        end
        n1 = sum(num_points, panels; init = 0)
        push!(ranges, n0+1:n1); n0 = n1
    end
    itf = DielectricInterface{CurvedPanel, Float64}(panels, ein, eout)
    return CurvedMesh(itf, g, graded, powers, ranges, ppatch, pparam)
end
