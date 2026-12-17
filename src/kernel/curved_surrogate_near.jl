# Targets and tensor-product quadrature for GL sources. All offsets are in
# the source's anchor frame and the output uses the panel's v-fast ordering.

struct _CurvedGLPhysicalPosition
    high::NTuple{3,Float64}
    low::NTuple{3,Float64}
end

const _CURVED_GL_NO_PHYSICAL_POSITION =
    _CurvedGLPhysicalPosition((NaN,NaN,NaN),(0.0,0.0,0.0))

struct _CurvedGLNearTarget
    c::NTuple{2, Float64}
    w::NTuple{3, Float64}
    n::NTuple{3, Float64}
    normal_at_foot::Bool
    check_foot::Bool
    chart_anchored::Bool
    deferred_placement::Bool
    position::_CurvedGLPhysicalPosition

    function _CurvedGLNearTarget(c, w, n=(0.0, 0.0, 0.0);
                                 normal_at_foot::Bool=false, check_foot::Bool=true,
                                 chart_anchored::Bool=check_foot, deferred_placement::Bool=false,
                                 position=_CURVED_GL_NO_PHYSICAL_POSITION)
        all(t -> 0 <= t <= 1, c) || throw(ArgumentError("near target foot is outside the parameter square"))
        all(isfinite, w) && all(isfinite, n) || throw(ArgumentError("nonfinite near target"))
        return new(NTuple{2, Float64}(c), NTuple{3, Float64}(w), NTuple{3, Float64}(n),
                   normal_at_foot, check_foot, chart_anchored, deferred_placement, position)
    end
end

function _curved_gl_near_foot_step(c, w, yu, yv)
    a, b, d = _dot3(yu,yu), _dot3(yu,yv), _dot3(yv,yv)
    e, f = _dot3(yu,w), _dot3(yv,w)
    return _curved_gl_near_quadratic_step(c,a,b,d,e,f,muladd(a,d,-b*b))
end

# Minimize the distance model over the parameter square. If the
# unconstrained minimum is infeasible, minimize on each of its edges.
function _curved_gl_near_quadratic_step(c,a,b,d,e,f,det)
    if det > 0
        u, v = c[1] + (d*e - b*f)/det, c[2] + (a*f - b*e)/det
        0 <= u <= 1 && 0 <= v <= 1 && return (u,v)
    end
    # Compare the change in the squared residual. On a constrained edge
    # the absolute residual can round to the same value for both feet.
    best, err = c, 0.0
    for u in (0.0, 1.0)
        du = u - c[1]
        v = d > 0 ? clamp(c[2] + (f - b*du)/d, 0.0, 1.0) : c[2]
        dv = v - c[2]
        r2 = du*(a*du + b*dv - 2e) + dv*(b*du + d*dv - 2f)
        if r2 < err
            best, err = (u,v), r2
        end
    end
    for v in (0.0, 1.0)
        dv = v - c[2]
        u = a > 0 ? clamp(c[1] + (e - b*dv)/a, 0.0, 1.0) : c[1]
        du = u - c[1]
        r2 = du*(a*du + b*dv - 2e) + dv*(b*du + d*dv - 2f)
        if r2 < err
            best, err = (u,v), r2
        end
    end
    return best
end

function _curved_gl_near_foot(g, xh, xl)
    c = (0.5, 0.5)
    w = (xh .- _curved_surrogate_value(g, c)) .+ xl
    for _ in 1:24
        yu, yv = _curved_surrogate_tangents(g, c)
        trial = _curved_gl_near_foot_step(c, w, yu, yv)
        Δ = trial .- c
        maximum(abs, Δ) <= 8eps(Float64) && return trial
        err = _dot3(w,w)
        accepted = false
        for _ in 1:10
            next = (xh .- _curved_surrogate_value(g, trial)) .+ xl
            if _dot3(next,next) <= err
                c, w = trial, next
                accepted = true
                break
            end
            Δ = 0.5 .* Δ
            trial = c .+ Δ
        end
        accepted || break
    end
    return c
end

# Only placement needs compensated evaluation of the absolute surrogate
# position. Quadrature uses differences from the foot throughout.
@inline function _curved_gl_near_dd_step(x, a, b, f)
    p, e = _two_prod(x, a[1])
    s, t = _two_sum(p, f[1])
    h, l = _two_sum(s, -b[1])
    return _two_sum(h, ((e + t) + l) + (x*a[2] + f[2] - b[2]))
end

@inline function _curved_gl_near_dd_column(C, x, j, k)
    a = b = (0.0, 0.0)
    @inbounds for i in size(C,1):-1:2
        a, b = _curved_gl_near_dd_step(2x, a, b, (C[i,j][k], 0.0)), a
    end
    @inbounds return _curved_gl_near_dd_step(x, a, b, (C[1,j][k], 0.0))
end

@inline function _two_sum(a::_CurvedCoeff,b::_CurvedCoeff)
    s = a+b
    bb = s-a
    return s,(a-(s-bb))+(b-bb)
end

@inline function _two_prod(a::Float64,b::_CurvedCoeff)
    p = a*b
    return p,fma.(a,b,-p)
end

@inline function _curved_gl_near_dd_column(C, x, j)
    zero_coeff = zero(_CurvedCoeff)
    a = b = (zero_coeff,zero_coeff)
    @inbounds for i in size(C,1):-1:2
        a,b = _curved_gl_near_dd_step(2x,a,b,(C[i,j],zero_coeff)),a
    end
    @inbounds return _curved_gl_near_dd_step(x,a,b,(C[1,j],zero_coeff))
end

function _curved_gl_near_offset(g, c, xh, xl)
    x, ex = _two_sum(2c[1], -1.0)
    y, ey = _two_sum(2c[2], -1.0)
    C = g.coeffs
    yu, yv = _curved_surrogate_tangents(g, c)
    return ntuple(Val(3)) do k
        a = b = (0.0, 0.0)
        for j in size(C,2):-1:2
            a, b = _curved_gl_near_dd_step(2y, a, b, _curved_gl_near_dd_column(C,x,j,k)), a
        end
        hi, lo = _curved_gl_near_dd_step(y, a, b, _curved_gl_near_dd_column(C,x,1,k))
        h, e = _two_sum(xh[k], -hi)
        h + (e + ((xl[k] - lo) - (ex*yu[k] + ey*yv[k])/2))
    end
end

"""
    _CurvedGLNearTarget(c, w, n; normal_at_foot=false)
    _CurvedGLNearTarget(g, x, n; owner=nothing)

Supply a foot c in the parameter square and a displacement w = x-y(c)
from the original chart. This explicit constructor treats the supplied
displacement as chart-anchored. The physical constructor using g keeps
both parts of x so a panel cache can anchor the row before integration.
An owner pair (panel,node) uses its anchor and local node instead of
its rounded global position. An explicit w preserves small prescribed
offsets or offsets computed from higher-precision chart coordinates. Set
normal_at_foot=true only when n is normal to the exact chart at c.
An on-chart or numerically unresolved Dᵀ offset requires this certificate.
For nonzero offsets the quadrature keeps the full target-normal terms.
The normal can be omitted for SL.
"""
function _CurvedGLNearTarget(g::_CurvedSurrogate, x, n=(0.0, 0.0, 0.0); owner=nothing)
    xh, xl = _curved_gl_near_local_position(g, x, owner)
    return _curved_gl_near_physical_target(g,xh,xl,n)
end

function _curved_gl_near_physical_target(g,xh,xl,n;remember_position::Bool=true)
    position = remember_position ? _CurvedGLPhysicalPosition(Tuple(xh),Tuple(xl)) :
                                   _CURVED_GL_NO_PHYSICAL_POSITION
    c = _curved_gl_near_foot(g, xh, xl)
    w = _curved_gl_near_offset(g, c, xh, xl)
    # Finish at the precision of the compensated displacement. The
    # coarse line search can stop when its objective rounds to a tie.
    for _ in 1:6
        next, shift = _curved_gl_near_projected_step(g,c,w)
        shift <= _curved_gl_near_foot_tolerance(g,_norm3(w)) &&
            return _CurvedGLNearTarget(c,w,n;chart_anchored=false,position)
        trial = _curved_gl_near_offset(g,next,xh,xl)
        _dot3(trial,trial) <= (1+8eps(Float64))*_dot3(w,w) || break
        c, w = next, trial
    end
    c, w = _curved_gl_near_recover_foot(g,c,w,xh,xl)
    _, shift = _curved_gl_near_projected_step(g,c,w)
    verified = shift <= _curved_gl_near_foot_tolerance(g,_norm3(w))
    # A stalled fit still provides a compensated displacement from a
    # chart point. Keep that reference point without certifying a foot.
    return _CurvedGLNearTarget(c,w,n;check_foot=verified,chart_anchored=false,position)
end

@inline function _curved_gl_near_reanchor_target(panel,g,t,xh,xl)
    # The caller has already placed the physical foot. Grazing normal
    # actions can amplify fit roundoff anywhere a local rule needs that
    # foot, so use the original chart throughout this placement route.
    all(iszero,t.w) && return _curved_gl_near_chart_target(t,t.w)
    return _curved_gl_near_reanchor_close(panel,t,xh,xl)
end

const _CURVED_GL_FLOAT64_ANCHORS = Threads.Atomic{Int}(0)
_curved_gl_float64_anchors() = _CURVED_GL_FLOAT64_ANCHORS[]

_curved_near_dd_displacement(map,c,xh,xl) = nothing

@noinline function _curved_gl_near_reanchor_close(panel,t,xh,xl)
    w = _curved_near_dd_displacement(panel.lmap,t.c,xh,xl)
    w === nothing && (w = _curved_near_big_displacement(panel.lmap,t.c,xh,xl))
    # On-chart rows use their own normal and displacement certificate.
    all(iszero,w) && return _curved_gl_near_chart_target(t,t.w)
    return _curved_gl_near_chart_target(t,w)
end

@noinline function _curved_near_lifted_point(map::F,c) where F
    lifted = try
        map(BigFloat(c[1]),BigFloat(c[2]))
    catch err
        _surrogate_chart_error(err) || rethrow()
        nothing
    end
    return lifted !== nothing && any(x -> x isa BigFloat,lifted) ? lifted : nothing
end

@noinline function _curved_near_big_displacement(map::F,c,xh,xl) where F
    lifted = _curved_near_lifted_point(map,c)
    if lifted !== nothing
        return ntuple(Val(3)) do i
            Float64((BigFloat(xh[i])-BigFloat(lifted[i]))+BigFloat(xl[i]))
        end
    else
        Threads.atomic_add!(_CURVED_GL_FLOAT64_ANCHORS,1)
        foot = map(c...)
        ntuple(i -> (xh[i]-Float64(foot[i]))+xl[i],Val(3))
    end
end

_curved_gl_near_chart_target(t,w) =
    _CurvedGLNearTarget(t.c,w,t.n;normal_at_foot=t.normal_at_foot,check_foot=t.check_foot,chart_anchored=true)

const _CURVED_GL_UNANCHORED_REJECTIONS = Threads.Atomic{Int}(0)
_curved_gl_unanchored_rejections() = _CURVED_GL_UNANCHORED_REJECTIONS[]
const _CURVED_DEFERRED_REANCHORS = Threads.Atomic{Int}(0)
const _CURVED_DEFERRED_EXACT_ROWS = Threads.Atomic{Int}(0)
_curved_near_deferred_stats() =
    (reanchors=_CURVED_DEFERRED_REANCHORS[],exact_rows=_CURVED_DEFERRED_EXACT_ROWS[])

@inline _curved_gl_near_has_position(t) = !isnan(t.position.high[1])
@inline _curved_gl_near_unplaced(t) = t.deferred_placement || (!t.check_foot && t.c == (0.0,0.0))
@inline _curved_gl_near_anchor_ready(t) =
    t.chart_anchored || _curved_gl_near_unplaced(t) || (!_curved_gl_near_has_position(t) && !t.check_foot)

@inline _curved_gl_near_unplaced_target(w,n,hi,lo) =
    _CurvedGLNearTarget((0.0,0.0),Tuple(w),n;check_foot=false,
                        deferred_placement=true,position=_CurvedGLPhysicalPosition(Tuple(hi),Tuple(lo)))

@noinline function _curved_gl_near_reject_unanchored()
    Threads.atomic_add!(_CURVED_GL_UNANCHORED_REJECTIONS,1)
    throw(ArgumentError("a physical near target needs the original chart or a chart-relative displacement"))
end

function _curved_gl_near_anchor_target(panel,g,t)::_CurvedGLNearTarget
    t.chart_anchored && return t
    if !_curved_gl_near_has_position(t)
        _curved_gl_near_anchor_ready(t) || _curved_gl_near_reject_unanchored()
        return t
    end
    position = t.position
    if _curved_gl_near_unplaced(t)
        t = _curved_gl_near_physical_target(g,position.high,position.low,t.n;remember_position=false)
    end
    return _curved_gl_near_reanchor_target(panel,g,t,position.high,position.low)
end

@inline _curved_near_deferred_close(cache,t) =
    !t.chart_anchored && !t.normal_at_foot && _curved_gl_near_unplaced(t) &&
    (_curved_gl_near_has_position(t) || !all(iszero,t.w)) &&
    _curved_near_inside_placement_limit(cache,cache.origin+_CurvedCoeff(t.w))

@inline function _curved_gl_near_anchor_targets(lease!,rows,cache,targets,kernel,tiers)
    all(t -> _curved_gl_near_anchor_ready(t) && !_curved_near_deferred_close(cache,t),targets) && return targets
    return _curved_gl_near_pending_targets!(lease!,rows,cache,targets,kernel,tiers)
end

function _curved_near_deferred_position(cache,t)
    _curved_gl_near_has_position(t) && return t.position
    # Position-free deferred callers supply a rounded offset from the
    # surrogate origin. Retain the exact sum of those two Float64 inputs.
    parts = map(_two_sum,Tuple(cache.origin),t.w)
    return _CurvedGLPhysicalPosition(map(first,parts),map(last,parts))
end

@noinline function _curved_gl_near_pending_targets!(lease!,rows,cache,targets,kernel,
                                                    tiers)::Union{Nothing,Vector{_CurvedGLNearTarget}}
    g = cache.geometry
    placed = collect(targets)
    exact = Int[]
    for j in eachindex(placed)
        t = placed[j]
        if _curved_near_deferred_close(cache,t)
            kernel isa Val{:dt} && all(iszero,t.n) &&
                throw(ArgumentError("curved near Dᵀ requires a target normal"))
            x = _curved_near_deferred_position(cache,t)
            pending = _curved_gl_near_unplaced_target(t.w,t.n,x.high,x.low)
            trial = try
                anchored = _curved_gl_near_anchor_target(cache.panel,g,pending)
                if anchored.check_foot
                    _curved_gl_near_validate_target(g,anchored,kernel)
                    anchored
                else
                    nothing
                end
            catch err
                _surrogate_chart_error(err) || rethrow()
                nothing
            end
            if trial === nothing
                push!(exact,j)
            else
                placed[j] = trial
                Threads.atomic_add!(_CURVED_DEFERRED_REANCHORS,1)
            end
        elseif !_curved_gl_near_anchor_ready(t)
            placed[j] = _curved_gl_near_anchor_target(cache.panel,g,t)
        end
    end
    isempty(exact) && return placed
    # Keep exact rows out of both the scalar and grouped surrogate walks.
    start = firstindex(placed)
    for j in exact
        range = start:j-1
        if !isempty(range)
            tags = tiers === nothing ? nothing : view(tiers,range)
            lease!(view(rows,:,range),g,cache,view(placed,range),kernel,tags)
        end
        Threads.atomic_add!(_CURVED_DEFERRED_EXACT_ROWS,1)
        t = placed[j]
        x = _curved_near_deferred_position(cache,t)
        target = _curved_exact_near_target(cache.panel,nothing,x.high,t.n,x.low)
        all(iszero,target.w) &&
            throw(ArgumentError("could not certify a coincident deferred row for $(_curved_near_source(cache.panel)), target $t"))
        _curved_near_checked_deferred!(view(rows,:,j),cache,target,kernel) ||
            throw(ArgumentError("could not certify a deferred curved row for $(_curved_near_source(cache.panel)), target $t"))
        tiers === nothing || (tiers[j] = :exact_near)
        start = j+1
    end
    range = start:lastindex(placed)
    if !isempty(range)
        tags = tiers === nothing ? nothing : view(tiers,range)
        lease!(view(rows,:,range),g,cache,view(placed,range),kernel,tags)
    end
    return nothing
end

function _curved_gl_near_recover_anchor(cache,t)::_CurvedGLNearTarget
    t.chart_anchored && return t
    g = cache.geometry
    hi,lo = if _curved_gl_near_has_position(t)
        t.position.high,t.position.low
    elseif t.c == (0.0,0.0)
        parts = map(_two_sum,Tuple(cache.origin),t.w)
        map(first,parts),map(last,parts)
    else
        _curved_gl_near_dd_target(g,t)
    end
    target = _curved_gl_near_physical_target(g,hi,lo,t.n;remember_position=false)
    return _curved_gl_near_reanchor_target(cache.panel,g,target,hi,lo)
end

function _curved_near_origin_shift(panel,g)
    # The integrated fit is pinned at the rounded chart corner. A target
    # supplied in physical coordinates needs the translation between that
    # frame and the lifted chart. Foot-relative rows already cancel it.
    c = (0.0,0.0)
    lifted = _curved_near_lifted_point(panel.lmap,c)
    (lifted === nothing || !all(isfinite,lifted)) && return zero(_CurvedCoeff)
    hi,lo = _curved_gl_near_dd_position(g,c,zero(_CurvedCoeff))
    return _CurvedCoeff(ntuple(i -> Float64((BigFloat(hi[i])-lifted[i])+BigFloat(lo[i])),Val(3)))
end

function _curved_gl_near_descend(g,c,w,direction,scale)
    for _ in 1:20
        trial = clamp.(muladd.(scale,direction,c),0.0,1.0)
        trial == c && break
        # The two objectives can round to the same value near a foot.
        step, _ = _curved_surrogate_step(g,c,trial .- c)
        _dot3(step,step .- 2 .* w) <= 0 && return trial
        scale = scale > 1 ? max(1.0,scale/2) : scale/2
    end
    return c
end

function _curved_gl_near_recover_foot(g,c,w,xh,xl)
    for _ in 1:64
        next, shift = _curved_gl_near_projected_step(g,c,w)
        shift <= _curved_gl_near_foot_tolerance(g,_norm3(w)) && break
        d = _curved_surrogate_derivatives(g,c)
        h11 = _dot3(d.yu,d.yu) - _dot3(w,d.yuu)
        h12 = _dot3(d.yu,d.yv) - _dot3(w,d.yuv)
        h22 = _dot3(d.yv,d.yv) - _dot3(w,d.yvv)
        det = muladd(h11,h22,-h12*h12)
        if h11 > 0 && det > 0
            e, f = _dot3(d.yu,w), _dot3(d.yv,w)
            newton = _curved_gl_near_quadratic_step(c,h11,h12,h22,e,f,det)
            trial = _curved_gl_near_descend(g,c,w,newton .- c,1.0)
            if trial != c
                c = trial
                w = _curved_gl_near_offset(g,c,xh,xl)
                continue
            end
        end

        du,dv = next .- c
        tangent = du .* d.yu .+ dv .* d.yv
        curvature = du^2 .* d.yuu .+ (2du*dv) .* d.yuv .+ dv^2 .* d.yvv

        # Include chart curvature along the feasible projected direction.
        # This gives a Newton step along a free edge even when the full
        # distance Hessian is indefinite.
        slope = _dot3(w,tangent)
        hessian = _dot3(tangent,tangent) - _dot3(w,curvature)
        scale = 1.0
        if slope > 0 && hessian > 0
            u_edge = du > 0 ? 1.0 : 0.0
            v_edge = dv > 0 ? 1.0 : 0.0
            max_u = iszero(du) ? Inf : (u_edge - c[1])/du
            max_v = iszero(dv) ? Inf : (v_edge - c[2])/dv
            scale = min(slope/hessian,max_u,max_v)
        end
        trial = _curved_gl_near_descend(g,c,w,(du,dv),scale)
        trial == c && break
        c = trial
        w = _curved_gl_near_offset(g,c,xh,xl)
    end
    return c, w
end

function _curved_gl_near_local_position(g, x, ::Nothing)
    parts = _two_sum.(NTuple{3, Float64}(x), .-g.anchor)
    return map(first, parts), map(last, parts)
end

function _curved_gl_near_local_position(g, x, owner)
    Q, j = owner
    local_point = Q.lpoints[j]
    Q.lpoints === g.source_lpoints && throw(ArgumentError("source-panel nodes require self quadrature"))
    NTuple{3,Float64}(x) == Q.anchor .+ local_point ||
        throw(ArgumentError("target position does not match its owner node"))
    return _side_point_dd(Q.anchor, local_point, -1.0, g.anchor)
end

@inline _curved_gl_near_foot_tolerance(g,gap) = max(1e-8gap,32eps(Float64)*g.diameter)

function _curved_gl_near_projected_step(g,c,w)
    yu, yv = _curved_surrogate_tangents(g,c)
    next = _curved_gl_near_foot_step(c,w,yu,yv)
    Δ = next .- c
    return next,_norm3(Δ[1] .* yu .+ Δ[2] .* yv)
end

function _curved_gl_near_validate_target(g, t, kernel; allow_unplaced_foot = false)
    _curved_gl_near_anchor_ready(t) || _curved_gl_near_reject_unanchored()
    _curved_surrogate_has_collapsed_edge(g) &&
        throw(ArgumentError("curved near quadrature does not support collapsed chart edges"))
    gap = _norm3(t.w)
    if kernel isa Val{:dt}
        all(iszero,t.n) && throw(ArgumentError("curved near Dᵀ requires a target normal"))
        tolerance = 64eps(Float64)*max(_norm3(g.anchor),g.diameter)
        gap <= tolerance && !t.normal_at_foot &&
            throw(ArgumentError("an on-chart or unresolved Dᵀ offset requires an explicit normal certificate"))
    end
    if t.check_foot && !iszero(gap)
        _, shift = _curved_gl_near_projected_step(g,t.c,t.w)
        if !(shift <= _curved_gl_near_foot_tolerance(g,gap))
            allow_unplaced_foot && return false
            throw(ArgumentError("near target parameter $(t.c) is not a constrained foot at gap $gap"))
        end
    end
    return true
end

const _CURVED_GL_WHOLE_STRIP_CAPS = Threads.Atomic{Int}(0)
const _CURVED_GL_CLOSE_STRIP_CAPS = Threads.Atomic{Int}(0)

_curved_gl_strip_stats() = (whole_strip_caps=_CURVED_GL_WHOLE_STRIP_CAPS[],
                            close_strip_caps=_CURVED_GL_CLOSE_STRIP_CAPS[])

mutable struct _CurvedGLStripCaps
    whole::Int
    close::Int
end

struct _CurvedGLStripOrder
    lower::Vector{Int}
    added::Vector{Int}
    transfer::Matrix{Float64}
    bu::Matrix{Float64}
    bv::Matrix{Float64}
    moment::Matrix{Float64}
    row::Vector{Float64}
end

struct _CurvedGLNearWorkspace
    ru::TensorRule1D
    rv::TensorRule1D
    nodes::Vector{Float64}
    weights::Vector{Float64}
    radial::Vector{Float64}
    radial_weights::Vector{Float64}
    du::Vector{Float64}
    dv::Vector{Float64}
    bu::Matrix{Float64}
    bv::Matrix{Float64}
    kernel::Vector{Float64}
    values::Matrix{Float64}
    moment::Matrix{Float64}
    projection::Matrix{Float64}
    lu::Vector{Float64}
    lv::Vector{Float64}
    edge::Vector{Float64}
    # One column per u abscissa. Cache the slices when adjacent dyadic
    # rectangles reuse the same u interval.
    pos::Matrix{_CurvedCoeff}
    step::Matrix{_CurvedCoeff}
    second::Matrix{Float64}
    tu::Matrix{_CurvedCoeff}
    tv::Matrix{_CurvedCoeff}
    first::Vector{_CurvedCoeff}
    normal_second::Vector{Float64}
    local_u::Matrix{Float64}
    local_v::Matrix{Float64}
    local_tmp::Matrix{_CurvedCoeff}
    local_coeffs::Matrix{_CurvedCoeff}
    strip_refinements::Vector{_CurvedGLNearWorkspace}
    strip_comparison::Vector{Float64}
    strip_candidate::Vector{Float64}
    strip_caps::_CurvedGLStripCaps
    strip_order::Base.RefValue{Union{Nothing,_CurvedGLStripOrder}}
    panel::Union{Nothing,CurvedPanel}
end

function _curved_gl_near_gauss01(order)
    z, w = gausslegendre(order)
    return (z .+ 1) ./ 2, w ./ 2
end

"""
    _CurvedGLNearWorkspace(panel; order=max(18,p+10), radial_order=p+16, max_degree=64)

Cache Gauss rules and reserve the separable density stencil and contraction
buffers. Use one workspace per concurrent row stream with the same rules.
Increase the orders independently for quadrature refinement checks.
The workspace accommodates surrogates up to max_degree in each coordinate.
"""
function _CurvedGLNearWorkspace(panel::CurvedPanel;
                                order::Int=max(18, length(panel.ru.x)+10),
                                radial_order::Int=length(panel.ru.x)+16, max_degree::Int=64)
    ru, rv = panel.ru, panel.rv
    p = length(ru.x)
    is_gl_panel(panel) && ru.pw == rv.pw == 0 && length(rv.x) == p ||
        throw(ArgumentError("curved near rows require a square unweighted GL density rule"))
    min(order, radial_order) >= p || throw(ArgumentError("near Gauss orders must be at least the density order"))
    max_degree >= 0 || throw(ArgumentError("negative near geometry degree"))
    z, w = _curved_gl_near_gauss01(order)
    r, wr = _curved_gl_near_gauss01(radial_order)
    return _curved_gl_near_workspace(ru,rv,z,w,r,wr,max_degree+1,panel)
end

function _curved_gl_near_workspace(ru,rv,z,w,r,wr,m,panel=nothing)
    p, order = length(ru.x), length(z)
    lanes = _CURVED_SELF_LANES
    padded = lanes*cld(order, lanes)
    return _CurvedGLNearWorkspace(ru,rv,z,w,r,wr,zeros(padded),zeros(padded),
                                  zeros(order,p),zeros(padded,p),zeros(padded),zeros(padded,order),zeros(p,order),zeros(p,p),
                                  zeros(p),zeros(p),zeros(p),zeros(_CurvedCoeff,m,padded),
                                  zeros(_CurvedCoeff,m,padded),zeros(m,padded),
                                  zeros(_CurvedCoeff,m,padded),zeros(_CurvedCoeff,m,padded),
                                  zeros(_CurvedCoeff,m+1),zeros(m+1),
                                  zeros(m,m),zeros(m,m),zeros(_CurvedCoeff,m,m),
                                  zeros(_CurvedCoeff,m,m),_CurvedGLNearWorkspace[],Float64[],Float64[],
                                  _CurvedGLStripCaps(0,0),Ref{Union{Nothing,_CurvedGLStripOrder}}(nothing),panel)
end

function _curved_gl_workspace_for_panel(w,panel)
    return _CurvedGLNearWorkspace(panel.ru,panel.rv,w.nodes,w.weights,w.radial,w.radial_weights,
        w.du,w.dv,w.bu,w.bv,w.kernel,w.values,w.moment,w.projection,w.lu,w.lv,w.edge,
        w.pos,w.step,w.second,w.tu,w.tv,
        w.first,w.normal_second,w.local_u,w.local_v,w.local_tmp,w.local_coeffs,w.strip_refinements,
        w.strip_comparison,w.strip_candidate,_CurvedGLStripCaps(0,0),w.strip_order,panel)
end

_curved_gl_strip_stats(work::_CurvedGLNearWorkspace) =
    (whole_strip_caps=work.strip_caps.whole,close_strip_caps=work.strip_caps.close)

function _curved_gl_strip_order!(work)
    saved = work.strip_order[]
    saved === nothing || return saved
    nodes = work.nodes
    q,p = size(work.bu)
    lower = round.(Int,range(1,q;length=q-2))
    added = setdiff(1:q,lower)
    coarse = nodes[lower]
    bary = _curved_gcq_own_bary(coarse)
    transfer = zeros(length(lower),length(added))
    for (j,i) in enumerate(added)
        column = view(transfer,:,j)
        s = _barycentric!(column,coarse,bary,nodes[i])
        column ./= s
    end
    check = _CurvedGLStripOrder(lower,added,transfer,similar(work.bu),similar(work.bv),
                               similar(work.moment),zeros(p^2))
    work.strip_order[] = check
    return check
end

function _curved_gl_near_axis!(d, basis, L, rule, work, c, (a,b))
    scale = b-a
    n = length(work.nodes)
    # The kernel buffer is overwritten by the first column evaluation.
    denominator = work.kernel
    @inbounds @simd for l in 1:n
        d[l] = muladd(scale,work.nodes[l],a)
        denominator[l] = 0.0
    end
    @inbounds for i in eachindex(L)
        node,weight = rule.x[i],rule.bw[i]
        @simd for l in 1:n
            value = weight/((c+d[l])-node)
            basis[l,i] = value
            denominator[l] += value
        end
    end
    @inbounds for l in 1:n
        s = denominator[l]
        if !isfinite(s)
            s = _barycentric!(L,rule.x,rule.bw,c+d[l])
            for i in eachindex(L)
                basis[l,i] = L[i]
            end
        end
        denominator[l] = abs(scale)*work.weights[l]/s
    end
    @inbounds for i in eachindex(L)
        @simd for l in 1:n
            basis[l,i] *= denominator[l]
        end
    end
    # The padded lanes duplicate a valid displacement. Their density
    # projections are zero, and the duplicate keeps the kernel finite.
    @inbounds for l in length(work.nodes)+1:length(d)
        d[l] = d[length(work.nodes)]
    end
    return nothing
end

@inline function _curved_gl_near_kernel(::Val{:sl}, jac, d, nd)
    return jac*(1/(4π))/sqrt(_dot3(d,d))
end

@inline function _curved_gl_near_kernel(::Val{:dt}, jac, d, nd)
    r2 = _dot3(d,d)
    return jac*(1/(4π))*nd/(r2*sqrt(r2))
end

@inline function _curved_gl_near_eval(g, t, Δ, kernel::Val{:sl}, normal)
    yu, yv = _curved_surrogate_tangents(g, t.c .+ Δ)
    step, _ = _curved_surrogate_step(g, t.c, Δ)
    d = t.w .- step
    return _curved_gl_near_kernel(kernel, _norm3(_cross3(yu,yv)), d, 0.0)
end

@inline function _curved_gl_near_eval(g, t, Δ, kernel::Val{:dt}, normal)
    yu, yv = _curved_surrogate_tangents(g, t.c .+ Δ)
    d, nd = _curved_surrogate_target_step(g, t.c, Δ, t.w, t.n, normal)
    return _curved_gl_near_kernel(kernel, _norm3(_cross3(yu,yv)), d, nd)
end

@inline function _curved_gl_near_slice(C, y, m)
    a = b = zero(eltype(C))
    @inbounds for j in m:-1:2
        a, b = muladd(2y,a,C[j]-b), a
    end
    @inbounds return muladd(y,a,C[1]-b)
end

@inline function _curved_gl_near_slice_jet(C, y, d, m)
    z = zero(_CurvedCoeff)
    a = b = _SurrogateJet(z,z,z)
    @inbounds for j in m:-1:2
        a, b = _surrogate_jet_step(a,b,_SurrogateJet(C[j],z,z),2y,2d), a
    end
    @inbounds return _surrogate_jet_step(a,b,_SurrogateJet(C[1],z,z),y,d)
end

@inline function _curved_gl_near_coords(d,i,x)
    h = _CurvedSelfLane(ntuple(k -> @inbounds(2d[i+k-1]),Val(_CURVED_SELF_LANES)))
    return h, x .+ h
end

function _curved_gl_near_slices_u!(work,g,t,x,::Val{K}) where K
    m = size(g.coeffs,1)
    m1, m2 = max(1,m-1), max(1,m-2)
    @inbounds for j in axes(g.coeffs,2)
        base = _surrogate_cheb_column(g.coeffs,x,j)
        _surrogate_quotient!(work.first,g.coeffs,m,j,x)
        if K === :dt
            _surrogate_normal_quotient!(work.normal_second,work.first,m1,t.n,x)
        end
        for i in 1:_CURVED_SELF_LANES:length(work.du)
            h, z = _curved_gl_near_coords(work.du,i,x)
            q = _surrogate_cheb_lanes(work.first,m1,0,z)
            d = ntuple(k -> h .* q[k],Val(3))
            if K === :dt
                rem = h .* h .* _surrogate_cheb_lanes(work.normal_second,m2,0,z)
            end
            for k in 1:_CURVED_SELF_LANES
                s = _CurvedCoeff(d[1][k],d[2][k],d[3][k])
                work.pos[j,i+k-1] = base + s
                work.step[j,i+k-1] = s
                K === :dt && (work.second[j,i+k-1] = rem[k])
            end
        end
    end
    @inbounds for (slice,C) in ((work.tu,g.cu),(work.tv,g.cv))
        for j in axes(C,2), i in 1:_CURVED_SELF_LANES:length(work.du)
            _, z = _curved_gl_near_coords(work.du,i,x)
            q = _surrogate_cheb_lanes(C,j,z)
            for k in 1:_CURVED_SELF_LANES
                slice[j,i+k-1] = _CurvedCoeff(q[1][k],q[2][k],q[3][k])
            end
        end
    end
    return nothing
end

function _curved_gl_near_kernel_column!(work,g,t,i,y,wn,nu,nv,::Val{K}) where K
    m = size(g.coeffs,2)
    mu, mv = size(g.cu,2), size(g.cv,2)
    step = view(work.step,:,i)
    w = _CurvedCoeff(t.w) - _curved_gl_near_slice(step,y,m)

    # Synthetic division gives (Y(u,v)-Y(u,c_v))/(2Δv), including when
    # the two Chebyshev coordinates round to the same floating-point value.
    # A second division gives its tangentially subtracted normal component.
    _surrogate_quotient!(work.first,work.pos,m,i,y)
    m1, m2 = max(1,m-1), max(1,m-2)
    if K === :dt
        n = _CurvedCoeff(t.n)
        _surrogate_normal_quotient!(work.normal_second,work.first,m1,n,y)
        remainder = _curved_gl_near_slice(view(work.second,:,i),y,m)
        offset = wn - work.du[i]*nu - remainder
        mixed = nv + _dot3(n,_curved_gl_near_slice_jet(step,y,2.0,m).linear)
    end

    shift = (i-1)*size(work.tu,1)
    @inbounds for j in 1:_CURVED_SELF_LANES:length(work.dv)
        h, z = _curved_gl_near_coords(work.dv,j,y)
        q = _surrogate_cheb_lanes(work.first,m1,0,z)
        d = ntuple(k -> muladd.(-h,q[k],w[k]),Val(3))
        yu = _surrogate_cheb_lanes(work.tu,mu,shift,z)
        yv = _surrogate_cheb_lanes(work.tv,mv,shift,z)
        r2 = _surrogate_lane_norm2(d)
        jac2 = _surrogate_lane_norm2(_surrogate_lane_cross(yu,yv))
        inv_r2 = inv.(r2)
        kval = @. (1/(4π))*Core.Intrinsics.sqrt_llvm(jac2*inv_r2)
        if K === :dt
            a2 = _surrogate_cheb_lanes(work.normal_second,m2,0,z)
            nd = @. muladd(-h*h,a2,muladd(-h/2,mixed,offset))
            kval = @. kval*nd*inv_r2
        end
        for k in 1:_CURVED_SELF_LANES
            work.kernel[j+k-1] = kval[k]
        end
    end
    return nothing
end

const _CURVED_GL_LOCAL_RADIUS = 0.03125

# Columns hold the coefficients of T_j(x + 2radius*s) in powers of s.
function _curved_gl_local_axis!(A, x, m)
    fill!(A,0.0)
    A[1,1] = 1.0
    m == 1 && return nothing
    A[1,2], A[2,2] = x,2*_CURVED_GL_LOCAL_RADIUS
    @inbounds for j in 3:m, i in 1:j
        lower = i == 1 ? 0.0 : 4*_CURVED_GL_LOCAL_RADIUS*A[i-1,j-1]
        A[i,j] = muladd(2x,A[i,j-1],lower-A[i,j-2])
    end
    return nothing
end

function _curved_gl_near_local_series!(work,g,c)
    C, U, V = g.coeffs, work.local_u, work.local_v
    tmp, coeffs = work.local_tmp, work.local_coeffs
    m, n = size(C)
    m+n >= 8 && min(m,n) > 1 && max(m,n) <= 32 || return 0
    x,y = _surrogate_coordinate.(c)
    _curved_gl_local_axis!(U,x,m)
    _curved_gl_local_axis!(V,y,n)
    z = zero(_CurvedCoeff)
    # Accumulate each coefficient in its original summation order, but
    # update independent contiguous coefficients together.
    @inbounds for j in 1:n
        for i in 1:m
            tmp[i,j] = z
        end
        for k in 1:m
            c = C[k,j]
            @simd for i in 1:k
                tmp[i,j] = muladd(U[i,k],c,tmp[i,j])
            end
        end
    end
    fill!(coeffs,z)
    @inbounds for k in 1:n, j in 1:k
        s = V[j,k]
        @simd for i in 1:m
            coeffs[i,j] = muladd(s,tmp[i,k],coeffs[i,j])
        end
    end
    coeffs[1,1] = z
    variation = 0.0
    @inbounds for j in 1:n, i in 1:m
        order = i+j-2
        order > 1 && (variation += order*_norm3(coeffs[i,j]))
    end
    a,b = coeffs[2,1],coeffs[1,2]
    # Lower bound for the least stretch of the scaled chart on the local
    # square. Each discarded term is bounded in value and first derivative.
    scale = _norm3(_cross3(a,b))/(_norm3(a)+_norm3(b)) - variation
    scale > 0 || return 0
    tolerance = 16eps(Float64)*scale
    max_order = min(10,max(m,n)-1)
    discarded = 0.0
    @inbounds for order in (m+n-2):-1:2
        for i in max(1,order+2-n):min(m,order+1)
            discarded += order*_norm3(coeffs[i,order+2-i])
        end
        discarded > tolerance && return order <= max_order ? order : 0
    end
    return 1
end

@inline function _curved_gl_strip_boundary(t)
    u,v = t.c
    return iszero(u) || isone(u) || iszero(v) || isone(v)
end

_curved_near_affine_geometry(g) = all(C -> all(iszero,C),(g.cuu,g.cuv,g.cvv))

_curved_gl_strip_lift_normal(g,t) = _curved_gl_strip_boundary(t) && !_curved_near_affine_geometry(g)

function _curved_gl_local_slices!(work,t,degree,nu,nv,lift_normal,::Val{K}) where K
    C = work.local_coeffs
    @inbounds for i in eachindex(work.du)
        s = work.du[i]/_CURVED_GL_LOCAL_RADIUS
        for j in 1:degree+1
            a = b = zero(_CurvedCoeff)
            for k in (degree+2-j):-1:2
                a = muladd(s,a,C[k,j])
                b = muladd(s,b,(k-1)*C[k,j])
            end
            step = muladd(s,a,C[1,j])
            work.step[j,i] = step
            work.tu[j,i] = b
            if K === :dt
                if !lift_normal
                    work.second[j,i] = _dot3(t.n,step)
                elseif j == 1
                    # The constant vanishes at the foot. Evaluate the
                    # second-order remainder without its fitted tangent.
                    quadratic = 0.0
                    for k in (degree+1):-1:3
                        quadratic = muladd(s,quadratic,_dot3(t.n,C[k,1]))
                    end
                    work.second[j,i] = muladd(s*s,quadratic,work.du[i]*nu)
                elseif j == 2
                    work.second[j,i] = muladd(s,_dot3(t.n,a),_CURVED_GL_LOCAL_RADIUS*nv)
                else
                    work.second[j,i] = _dot3(t.n,step)
                end
            end
        end
    end
    return nothing
end

@inline _curved_gl_local_horner(s,a,b) = ntuple(k -> muladd.(s,a[k],b[k]),Val(3))

@noinline function _curved_gl_local_kernel_column!(work,t,i,degree,wn,::Val{K}) where K
    z = zero(_CurvedSelfLane)
    offset = _CurvedCoeff(t.w) - work.step[1,i]
    jac_scale = inv(4π*_CURVED_GL_LOCAL_RADIUS^2)
    @inbounds for l in 1:_CURVED_SELF_LANES:length(work.dv)
        v = _CurvedSelfLane(ntuple(k -> work.dv[l+k-1]/_CURVED_GL_LOCAL_RADIUS,
                                  Val(_CURVED_SELF_LANES)))
        a = av = au = (z,z,z)
        an = z
        for j in (degree+1):-1:2
            av = _curved_gl_local_horner(v,av,a)
            a = _curved_gl_local_horner(v,a,work.step[j,i])
            au = _curved_gl_local_horner(v,au,work.tu[j,i])
            K === :dt && (an = muladd.(v,an,work.second[j,i]))
        end
        d = _curved_gl_local_horner(-v,a,offset)
        yu = _curved_gl_local_horner(v,au,work.tu[1,i])
        yv = _curved_gl_local_horner(v,av,a)
        r2 = _surrogate_lane_norm2(d)
        jac2 = _surrogate_lane_norm2(_surrogate_lane_cross(yu,yv))
        inv_r2 = inv.(r2)
        value = @. jac_scale*Core.Intrinsics.sqrt_llvm(jac2*inv_r2)
        if K === :dt
            nd = muladd.(-v,an,wn-work.second[1,i])
            value = @. value*nd*inv_r2
        end
        for k in 1:_CURVED_SELF_LANES
            work.kernel[l+k-1] = value[k]
        end
    end
    return nothing
end

@inline function _curved_gl_local_contains(u,v)
    return max(abs(u[1]),abs(u[2]),abs(v[1]),abs(v[2])) <= _CURVED_GL_LOCAL_RADIUS
end

function _curved_gl_near_rectangle!(row,g,work,t,u,v,prev_u,prev_v,x,y,wn,nu,nv,kernel,degree,order_check)
    use_local = degree > 0 && _curved_gl_local_contains(u,v)
    was_local = degree > 0 && _curved_gl_local_contains(prev_u,prev_v)
    if u != prev_u
        _curved_gl_near_axis!(work.du,work.bu,work.lu,work.ru,work,t.c[1],u)
        order_check === nothing || _curved_gcq_own_embed!(order_check.bu,order_check,work.bu)
    end
    if u != prev_u || use_local != was_local
        if use_local
            _curved_gl_local_slices!(work,t,degree,nu,nv,_curved_gl_strip_lift_normal(g,t),kernel)
        else
            _curved_gl_near_slices_u!(work,g,t,x,kernel)
        end
    end
    if v != prev_v
        _curved_gl_near_axis!(work.dv,work.bv,work.lv,work.rv,work,t.c[2],v)
        order_check === nothing || _curved_gcq_own_embed!(order_check.bv,order_check,work.bv)
    end
    p = length(work.lu)
    @inbounds for i in eachindex(work.nodes)
        if use_local
            _curved_gl_local_kernel_column!(work,t,i,degree,wn,kernel)
        else
            _curved_gl_near_kernel_column!(work,g,t,i,y,wn,nu,nv,kernel)
        end
        copyto!(work.values,(i-1)*length(work.kernel)+1,work.kernel,1,length(work.kernel))
    end
    # The fine and embedded projections use the same kernel samples.
    BLAS.gemm!('T','N',1.0,work.bv,work.values,0.0,work.moment)
    BLAS.gemm!('N','N',1.0,work.moment,work.bu,0.0,work.projection)
    @inbounds @simd for i in eachindex(row)
        row[i] += work.projection[i]
    end
    if order_check !== nothing
        BLAS.gemm!('T','N',1.0,order_check.bv,work.values,0.0,order_check.moment)
        BLAS.gemm!('N','N',1.0,order_check.moment,order_check.bu,0.0,work.projection)
        @inbounds @simd for i in eachindex(order_check.row)
            order_check.row[i] += work.projection[i]
        end
    end
    return nothing
end

function _curved_gl_strip_distance2(metric, u, v)
    # Minimize the first fundamental form on all four edges when the
    # orthogonal projection into the linearized chart is outside the box.
    a, b, d, det, uc, vc, normal2 = metric
    u0, u1 = minmax(u[1]-uc,u[2]-uc)
    v0, v1 = minmax(v[1]-vc,v[2]-vc)
    u0 <= 0 <= u1 && v0 <= 0 <= v1 && return normal2
    best = Inf
    for x in (u0,u1)
        y = clamp(-b*x/d,v0,v1)
        best = min(best, d*(y+(b/d)*x)^2+(det/d)*x^2)
    end
    for y in (v0,v1)
        x = clamp(-b*y/a,u0,u1)
        best = min(best, a*(x+(b/a)*y)^2+(det/a)*y^2)
    end
    return best+normal2
end

function _curved_gl_strip_subrectangles!(row,g,work,t,u,v,prev_u,prev_v,x,y,wn,nu,nv,
                                        kernel,degree,pieces,order_check)
    if pieces == 1
        _curved_gl_near_rectangle!(row,g,work,t,u,v,prev_u,prev_v,x,y,wn,nu,nv,kernel,degree,order_check)
        return u,v
    end
    us,vs = range(u...;length=pieces+1),range(v...;length=pieces+1)
    for i in 1:pieces, j in 1:pieces
        a,b = (us[i],us[i+1]),(vs[j],vs[j+1])
        (a[1] == a[2] || b[1] == b[2]) && continue
        _curved_gl_near_rectangle!(row,g,work,t,a,b,prev_u,prev_v,x,y,wn,nu,nv,kernel,degree,order_check)
        prev_u,prev_v = a,b
    end
    return prev_u,prev_v
end

function _curved_gl_strip_partition!(row,g,work,t,u,v,prev_u,prev_v,x,y,wn,nu,nv,
                                    kernel,metric,degree,pieces,order_check)::Tuple{NTuple{2,Float64},NTuple{2,Float64}}
    a, b, d = metric
    du, dv = abs(u[2]-u[1]), abs(v[2]-v[1])
    usq, vsq = a*du^2, d*dv^2
    diameter2 = usq + vsq + 2abs(b)*du*dv
    if _curved_gl_strip_distance2(metric,u,v) >= 0.16diameter2
        return _curved_gl_strip_subrectangles!(row,g,work,t,u,v,prev_u,prev_v,x,y,wn,nu,nv,kernel,degree,pieces,order_check)
    end
    if usq >= vsq
        m = (u[1]+u[2])/2
        if m != u[1] && m != u[2]
            p,q = _curved_gl_strip_partition!(row,g,work,t,(u[1],m),v,prev_u,prev_v,
                                             x,y,wn,nu,nv,kernel,metric,degree,pieces,order_check)
            return _curved_gl_strip_partition!(row,g,work,t,(m,u[2]),v,p,q,
                                               x,y,wn,nu,nv,kernel,metric,degree,pieces,order_check)
        end
    end
    m = (v[1]+v[2])/2
    if m != v[1] && m != v[2]
        p,q = _curved_gl_strip_partition!(row,g,work,t,u,(v[1],m),prev_u,prev_v,
                                         x,y,wn,nu,nv,kernel,metric,degree,pieces,order_check)
        return _curved_gl_strip_partition!(row,g,work,t,u,(m,v[2]),p,q,
                                           x,y,wn,nu,nv,kernel,metric,degree,pieces,order_check)
    end
    # Offsets at the floating-point split limit still have a stable
    # displacement from the foot, even when a midpoint has rounded away.
    return _curved_gl_strip_subrectangles!(row,g,work,t,u,v,prev_u,prev_v,x,y,wn,nu,nv,kernel,degree,pieces,order_check)
end

_curved_near_normal_dot(n,a) = Float64(_dot3(_DD.(n),_DD.(Float64.(a))))

_curved_near_surrogate_normal(g,t) = (_dot3(t.n,_surrogate_jet(g,t.c,(1.0,0.0)).linear),
                                    _dot3(t.n,_surrogate_jet(g,t.c,(0.0,1.0)).linear))

const _CURVED_NEAR_FLOAT_NORMALS = Threads.Atomic{Int}(0)
const _CURVED_NEAR_JET_NORMALS = Threads.Atomic{Int}(0)
const _CURVED_NEAR_DMAP_WITNESSES = Threads.Atomic{Int}(0)
const _CURVED_NEAR_STENCIL_WITNESSES = Threads.Atomic{Int}(0)
const _CURVED_NEAR_FLOAT_CHART_NORMALS = Threads.Atomic{Int}(0)
const _CURVED_NEAR_NORMAL_REJECTIONS = Threads.Atomic{Int}(0)
const _CURVED_NEAR_NONFINITE_ROWS = Threads.Atomic{Int}(0)

_curved_near_normal_stats() =
    (float_normals=_CURVED_NEAR_FLOAT_NORMALS[],jet_normals=_CURVED_NEAR_JET_NORMALS[],
     dmap_witnesses=_CURVED_NEAR_DMAP_WITNESSES[],stencil_witnesses=_CURVED_NEAR_STENCIL_WITNESSES[],
     float_chart_normals=_CURVED_NEAR_FLOAT_CHART_NORMALS[],
     normal_rejections=_CURVED_NEAR_NORMAL_REJECTIONS[],nonfinite_rows=_CURVED_NEAR_NONFINITE_ROWS[])

_curved_near_source(panel::CurvedPanel) = "panel at $(panel.anchor), first node $(first(panel.points))"
_curved_near_source(::Nothing) = "prepared source without a chart"
_curved_near_source(g::_CurvedSurrogate) = "surrogate at $(first(g.source_lpoints)) in the source chart"

@noinline function _curved_near_nonfinite(source,targets)
    Threads.atomic_add!(_CURVED_NEAR_NONFINITE_ROWS,length(targets))
    throw(ArgumentError("curved near quadrature produced a nonfinite row for $(_curved_near_source(source)), targets $targets"))
end

function _curved_near_check_rows(rows::AbstractMatrix,source,targets)
    if !all(isfinite,rows)
        rejected = findall(column -> !all(isfinite,column),eachcol(rows))
        _curved_near_nonfinite(source,targets[rejected])
    end
    return rows
end

function _curved_near_check_rows(row::AbstractVector,source,target)
    all(isfinite,row) || _curved_near_nonfinite(source,(target,))
    return row
end

function _curved_near_lifted_normal(tangents,n,::Type{T}=Float64) where T
    tangents === nothing && return nothing
    all(tangent -> all(isfinite,tangent) &&
                   any(x -> x isa BigFloat && !iszero(x),tangent),tangents) || return nothing
    projected = map(tangent -> T(_dot3(n,tangent)),tangents)
    return all(isfinite,projected) ? projected : nothing
end

function _curved_near_position_normal(chart,c,origin,n,axis,h)
    h = c[axis] <= 1//2 ? h : -h
    coeffs = (48,-36,16,-3)
    projected = zero(h)
    for i in eachindex(coeffs)
        uv = axis == 1 ? (c[1]+i*h,c[2]) : (c[1],c[2]+i*h)
        point = chart(uv...)
        any(x -> x isa BigFloat,point) && all(isfinite,point) || return oftype(h,NaN)
        projected += coeffs[i]*_dot3(n,point .- origin)
    end
    return projected/(12h)
end

@noinline function _curved_near_checked_normal(panel,chart,g,t,c,n)
    tangents = try
        _surrogate_fit_tangents(panel,t.c...)
    catch err
        _surrogate_chart_error(err) || rethrow()
        nothing
    end
    if tangents !== nothing && all(tangent -> all(isfinite,tangent),tangents)
        Threads.atomic_add!(_CURVED_NEAR_FLOAT_NORMALS,1)
    else
        Threads.atomic_add!(_CURVED_NEAR_JET_NORMALS,1)
    end
    dmap = try
        panel.dmap === nothing ? nothing : _curved_near_lifted_normal(panel.dmap(c...),n,BigFloat)
    catch err
        _surrogate_chart_error(err) || rethrow()
        nothing
    end
    # A callback can return BigFloat values after evaluating in Float64.
    # Compare against two independent position stencils before rounding
    # the small normal projections. At a corner use only inward points.
    budget = ldexp(BigFloat(g.diameter)*_norm3(n),-72)
    stencil = try
        origin = chart(c...)
        if any(x -> x isa BigFloat,origin) && all(isfinite,origin)
            h = ldexp(one(c[1]),-22)
            coarse = ntuple(i -> _curved_near_position_normal(chart,c,origin,n,i,h),Val(2))
            fine = ntuple(i -> _curved_near_position_normal(chart,c,origin,n,i,h/2),Val(2))
            maximum(abs,coarse .- fine) <= budget ? fine : nothing
        end
    catch err
        _surrogate_chart_error(err) || rethrow()
        nothing
    end
    if stencil === nothing || !all(x -> isfinite(Float64(x)),stencil)
        if _surrogate_sample_type(panel) === Float64
            return _curved_near_float_chart_normal(panel,chart,g,t,tangents)
        end
        _curved_near_reject_normal(panel,t)
    end
    if dmap !== nothing && maximum(abs,dmap .- stencil) <= budget
        Threads.atomic_add!(_CURVED_NEAR_DMAP_WITNESSES,1)
        return Float64.(dmap)
    end
    Threads.atomic_add!(_CURVED_NEAR_STENCIL_WITNESSES,1)
    return Float64.(stencil)
end

_curved_near_finite_tangents(tangents) =
    tangents !== nothing && all(tangent -> all(isfinite,tangent),tangents)

_curved_near_float_stencil(chart,c,origin,axis,h) =
    first(_curved_near_float_stencil_error(chart,c,origin,axis,h,(0.0,0.0,0.0)))

function _curved_near_float_stencil_error(chart,c,origin,axis,h,anchor)
    h = c[axis] <= 0.5 ? h : -h
    uv = axis == 1 ? (h,0.0) : (0.0,h)
    derivative = (0.0,0.0,0.0)
    input_scale = 0.0
    # A local map can round the absolute position before subtracting the
    # anchor. Allow 2eps(Float64)*norm(anchor) with the 8eps factor below.
    anchor_scale = _norm3(anchor)/4
    for (i,coefficient) in enumerate((48,-36,16,-3))
        point = chart(muladd.(i,uv,c)...)
        offset = point .- origin
        derivative = muladd.(coefficient,offset,derivative)
        input_scale += abs(coefficient)*(_norm3(point)+_norm3(origin)+_norm3(offset)+anchor_scale)
    end
    tangent = derivative ./ (12h)
    # Scale roundoff by the translated positions and the parameter step.
    # Include the rounding of the displaced parameters in addition to
    # the position differences and the weighted sum.
    rounding = 8eps(Float64)*(input_scale/12+_norm3(tangent))/abs(h)
    return tangent,rounding
end

@noinline function _curved_near_float_chart_normal(panel,chart,g,t,tangents)
    u,v = t.c
    jet = try
        (_map_derivative(x -> chart(x,v),u),_map_derivative(y -> chart(u,y),v))
    catch err
        _surrogate_chart_error(err) || rethrow()
        nothing
    end
    best = _curved_near_finite_tangents(jet) ? jet : tangents
    positions = panel.lmap
    origin = positions(u,v)
    coarse_samples = ntuple(i -> _curved_near_float_stencil_error(positions,t.c,origin,i,0x1p-10,panel.anchor),Val(2))
    fine_samples = ntuple(i -> _curved_near_float_stencil_error(positions,t.c,origin,i,0x1p-11,panel.anchor),Val(2))
    coarse,fine = map(first,coarse_samples),map(first,fine_samples)
    if _curved_near_finite_tangents(best) && _curved_near_finite_tangents(fine) && _curved_near_finite_tangents(coarse)
        # This comparison detects broken derivative rules. Float64
        # positions do not certify the small grazing normal projection.
        for i in 1:2
            allowance = 8*_norm3(coarse[i].-fine[i]) + last(coarse_samples[i]) + last(fine_samples[i])
            if !(_norm3(best[i].-fine[i]) <= allowance)
                Threads.atomic_add!(_CURVED_NEAR_NORMAL_REJECTIONS,1)
                throw(ArgumentError("grazing curved Dᵀ chart derivatives disagree with Float64 positions for $(_curved_near_source(panel)), target $t"))
            end
        end
    elseif !_curved_near_finite_tangents(best)
        _curved_near_finite_tangents(fine) || _curved_near_reject_normal(panel,t)
        best = fine
    end
    Threads.atomic_add!(_CURVED_NEAR_FLOAT_CHART_NORMALS,1)
    _warn_curved_float_chart()
    return map(tangent -> _curved_near_normal_dot(t.n,tangent),best)
end

const _CURVED_FLOAT_CHART_WARNING =
    "Grazing Dᵀ accuracy is limited by Float64 chart evaluation. With Float64-only positions, " *
    "the relative row error scales roughly as the chart's position error divided by the target distance to the panel. " *
    "It was about 4e-6 at 1e-7 panel diameters on a unit lens and can grow for closer targets or charts far from the origin."

@noinline function _warn_curved_float_chart()
    warning = _curved_normal_warning()
    if warning === nothing
        @warn _CURVED_FLOAT_CHART_WARNING maxlog=1
    elseif !Threads.atomic_cas!(warning,false,true)
        @warn _CURVED_FLOAT_CHART_WARNING
    end
    return nothing
end

@noinline function _curved_near_reject_normal(panel,t)
    Threads.atomic_add!(_CURVED_NEAR_NORMAL_REJECTIONS,1)
    throw(ArgumentError("grazing curved Dᵀ strips require verifiable BigFloat tangents for $(_curved_near_source(panel)), target $t"))
end

function _curved_near_normal_linear(panel,g,t)
    # An affine surrogate already has constant tangents. Keep prepared
    # affine rows independent of the chart callbacks.
    if panel === nothing || _curved_near_affine_geometry(g)
        return _curved_near_surrogate_normal(g,t)
    end
    # A graded panel can differentiate its patch directly. The anchor
    # shift in its local position has zero derivative.
    direct = _curved_gl_self_direct_lift(panel.lmap)
    chart = direct === nothing ? panel.lmap : direct
    u,v = BigFloat.(t.c)
    n = BigFloat.(t.n)
    lifted = try
        _map_derivative(s -> chart(s,v),u),_map_derivative(s -> chart(u,s),v)
    catch err
        _surrogate_chart_error(err) || rethrow()
        nothing
    end
    projected = _curved_near_lifted_normal(lifted,n)
    projected !== nothing && return projected
    return _curved_near_checked_normal(panel,chart,g,t,(u,v),n)
end

function _curved_gl_near_strip_setup!(g,work,t,kernel,local_geometry)
    yu, yv = _curved_surrogate_tangents(g,t.c)
    x, y = _surrogate_coordinate.(t.c)
    wn = _dot3(t.n,t.w)
    # A constrained boundary foot can have a grazing displacement.
    # Project the original chart tangents before rounding their small
    # normal components, and use the surrogate for the quadratic remainder.
    nu = nv = 0.0
    if kernel isa Val{:dt}
        panel = work.panel
        lift_normal = _curved_gl_strip_lift_normal(g,t)
        lift_normal && (wn = _curved_near_normal_dot(t.n,t.w))
        if lift_normal && panel !== nothing && panel.lpoints === g.source_lpoints
            nu,nv = _curved_near_normal_linear(panel,g,t)::NTuple{2,Float64}
        else
            nu,nv = _curved_near_surrogate_normal(g,t)
        end
    end
    a, b, d = _dot3(yu,yu), _dot3(yu,yv), _dot3(yv,yv)
    e, f = _dot3(yu,t.w), _dot3(yv,t.w)
    n = _cross3(yu,yv)
    det = _dot3(n,n)
    det > 0 || throw(ArgumentError("singular chart metric at curved near target"))
    metric = (a,b,d,det,(d*e-b*f)/det,(a*f-b*e)/det,_dot3(n,t.w)^2/det)
    su, sv = sqrt(a), sqrt(d)
    gap = _norm3(t.w)
    degree = local_geometry && gap < 2e-3g.diameter ?
             _curved_gl_near_local_series!(work,g,t.c) : 0
    return x,y,wn,nu,nv,metric,su,sv,gap,degree
end

function _curved_gl_near_strips!(row, g, work, t, kernel,
                                 bounds=(0.0,1.0,0.0,1.0),
                                 local_geometry=bounds == (0.0,1.0,0.0,1.0),pieces=1,split=0.5,
                                 setup=_curved_gl_near_strip_setup!(g,work,t,kernel,local_geometry),order_check=nothing)
    x,y,wn,nu,nv,metric,su,sv,gap,degree = setup
    prev_u = prev_v = (NaN, NaN)
    u0, u1, v0, v1 = bounds
    for us in (u0-t.c[1], u1-t.c[1]), vs in (v0-t.c[2], v1-t.c[2])
        (iszero(us) || iszero(vs)) && continue
        u, v = us, vs
        # Peel the outer part of the longer metric side. The two directions
        # alternate once the sides have become comparable.
        while max(abs(u)*su, abs(v)*sv) > gap
            if abs(u)*su >= abs(v)*sv
                next = split*u
                next == u && break
                iu, iv = (next,u), (0.0,v)
                u = next
            else
                next = split*v
                next == v && break
                iu, iv = (0.0,u), (next,v)
                v = next
            end
            prev_u, prev_v = _curved_gl_strip_partition!(row,g,work,t,iu,iv,prev_u,prev_v,
                                                       x,y,wn,nu,nv,kernel,metric,degree,pieces,order_check)
        end
        # A window wholly inside the metric gap has no outer strip. Split
        # its longer side in the width check so it still changes the grid.
        if split != 0.5 && u == us && v == vs
            if abs(u)*su >= abs(v)*sv && 0 < abs(split*u) < abs(u)
                prev_u, prev_v = _curved_gl_strip_partition!(row,g,work,t,(split*u,u),(0.0,v),prev_u,prev_v,
                    x,y,wn,nu,nv,kernel,metric,degree,pieces,order_check)
                u *= split
            elseif 0 < abs(split*v) < abs(v)
                prev_u, prev_v = _curved_gl_strip_partition!(row,g,work,t,(0.0,u),(split*v,v),prev_u,prev_v,
                    x,y,wn,nu,nv,kernel,metric,degree,pieces,order_check)
                v *= split
            end
        end
        iu, iv = (0.0,u), (0.0,v)
        prev_u, prev_v = _curved_gl_strip_partition!(row,g,work,t,iu,iv,prev_u,prev_v,
                                                   x,y,wn,nu,nv,kernel,metric,degree,pieces,order_check)
    end
    return row
end

function _curved_gl_near_strip_refinement!(work,increment)
    refinements = work.strip_refinements
    order = length(work.nodes)+increment
    for candidate in refinements
        length(candidate.nodes) == order && return candidate
    end
    z,w = _curved_gl_near_gauss01(order)
    fine = _curved_gl_near_workspace(work.ru,work.rv,z,w,work.radial,work.radial_weights,size(work.pos,1),work.panel)
    push!(refinements,fine)
    return fine
end

function _curved_gl_near_certified_strips!(row,g,work,t,kernel;max_levels=3)
    bounds = (0.0,1.0,0.0,1.0)
    comparison = work.strip_comparison
    resize!(comparison,length(row))
    _curved_gl_near_strips!(row,g,work,t,kernel)
    for level in 1:max_levels
        fine = _curved_gl_near_strip_refinement!(work,8level)
        pieces = 1 << (level-1)
        fill!(comparison,0.0)
        _curved_gl_near_strips!(comparison,g,fine,t,kernel,bounds,true,pieces)
        order_error = sum(i -> abs(row[i]-comparison[i]),eachindex(row))
        fill!(row,0.0)
        _curved_gl_near_strips!(row,g,fine,t,kernel,bounds,true,2pieces)
        width_error = sum(i -> abs(row[i]-comparison[i]),eachindex(row))
        # The comparison row holds one parameter fixed in each test.
        # Its two differences use a single budget for the complete row.
        if order_error+width_error <= 2.5e-13sum(abs,comparison)
            return copyto!(row,comparison)
        end
    end
    # Retain the stable, highest-order composite evaluation when the
    # convergence test reaches its refinement limit.
    work.strip_caps.whole += 1
    Threads.atomic_add!(_CURVED_GL_WHOLE_STRIP_CAPS,1)
    return row
end

function _curved_gl_near_window_width!(row,g,work,t,kernel,bounds,setup,candidate,comparison,order_error)
    scale = sum(i -> abs(row[i]+candidate[i]),eachindex(row))
    budget = 1e-13scale
    isfinite(scale) && order_error <= budget || return false
    fill!(comparison,0.0)
    # Change only the peel widths for the second comparison. A shifted
    # peel is not a refinement of the candidate and can have a larger
    # error. Only the combined order and width estimate gates acceptance.
    _curved_gl_near_strips!(comparison,g,work,t,kernel,bounds,true,1,0.625,setup)
    width_error = sum(i -> abs(candidate[i]-comparison[i]),eachindex(row))
    order_error+width_error <= budget || return false
    row .+= candidate
    return true
end

function _curved_gl_near_window_composite!(row,g,work,t,kernel,bounds,candidate,comparison)
    # If the centered polynomial and the shifted strip grids did not
    # converge, check a composite rule on the full surrogate directly.
    setup = _curved_gl_near_strip_setup!(g,work,t,kernel,false)
    low = _curved_gl_near_strip_refinement!(work,16)
    for level in 1:2
        high = _curved_gl_near_strip_refinement!(work,16+8level)
        pieces = 1 << (level-1)
        fill!(candidate,0.0)
        _curved_gl_near_strips!(candidate,g,low,t,kernel,bounds,false,pieces,0.5,setup)
        fill!(comparison,0.0)
        _curved_gl_near_strips!(comparison,g,high,t,kernel,bounds,false,pieces,0.5,setup)
        order_error = sum(i -> abs(candidate[i]-comparison[i]),eachindex(row))
        fill!(candidate,0.0)
        _curved_gl_near_strips!(candidate,g,high,t,kernel,bounds,false,2pieces,0.5,setup)
        width_error = sum(i -> abs(candidate[i]-comparison[i]),eachindex(row))
        scale = sum(i -> abs(row[i]+candidate[i]),eachindex(row))
        if isfinite(scale) && order_error+width_error <= 2.5e-13scale
            row .+= candidate
            return true
        end
        low = high
    end
    return false
end

function _curved_gl_near_certified_window!(row,g,work,t,kernel,bounds,max_levels;count_cap=true)
    if max_levels > 0
        comparison, candidate = work.strip_comparison,work.strip_candidate
        resize!(comparison,length(row))
        resize!(candidate,length(row))
        setup = _curved_gl_near_strip_setup!(g,work,t,kernel,true)
        order_check = _curved_gl_strip_order!(work)
        fill!(candidate,0.0)
        fill!(order_check.row,0.0)
        # Both interpolants use the same kernel points. The lower cardinal
        # is represented exactly in the fine cardinal basis before applying
        # the density moments. The second sweep changes strip width only.
        _curved_gl_near_strips!(candidate,g,work,t,kernel,bounds,true,1,0.5,setup,order_check)
        order_error = sum(i -> abs(candidate[i]-order_check.row[i]),eachindex(row))
        _curved_gl_near_window_width!(row,g,work,t,kernel,bounds,setup,candidate,comparison,order_error) && return true
        degree = last(setup)
        coefficients = 1:degree+1
        for level in 1:max_levels
            copyto!(comparison,candidate)
            fine = _curved_gl_near_strip_refinement!(work,4level)
            if degree > 0
                copyto!(view(fine.local_coeffs,coefficients,coefficients),
                        view(work.local_coeffs,coefficients,coefficients))
            end
            fill!(candidate,0.0)
            _curved_gl_near_strips!(candidate,g,fine,t,kernel,bounds,true,1,0.5,setup)
            order_error = sum(i -> abs(candidate[i]-comparison[i]),eachindex(row))
            _curved_gl_near_window_width!(row,g,fine,t,kernel,bounds,setup,candidate,comparison,order_error) && return true
        end
        _curved_gl_near_window_composite!(row,g,work,t,kernel,bounds,candidate,comparison) && return true
    end
    if count_cap
        work.strip_caps.close += 1
        Threads.atomic_add!(_CURVED_GL_CLOSE_STRIP_CAPS,1)
    end
    return false
end

function _curved_gl_near_fan!(row, g, work, t, kernel, normal)
    yu, yv = _curved_surrogate_tangents(g, t.c)
    p = length(work.lu)
    for across_u in (true,false)
        alpha, beta = across_u ? reverse(t.c) : t.c
        ya, yb = across_u ? (yv,yu) : (yu,yv)
        along = across_u ? work.rv : work.ru
        across = across_u ? work.ru : work.rv
        for side in (-beta,1-beta)
            iszero(side) && continue
            center = clamp(alpha - side*_dot3(ya,yb)/_dot3(ya,ya), 0.0, 1.0)
            scale = _norm3((center-alpha) .* ya .+ side .* yb)/_norm3(ya)
            isfinite(scale) && scale > 0 || throw(ArgumentError("singular chart metric at on-chart near target"))
            lo, hi = asinh(-center/scale), asinh((1-center)/scale)
            pieces = ceil(Int, (hi-lo)/1.5)
            span = (hi-lo)/pieces
            @inbounds for k in eachindex(work.radial)
                r = work.radial[k]
                db = r*side
                sb = _barycentric!(work.lv, across.x, across.bw, beta + db)
                wb = r*abs(side)*work.radial_weights[k]/sb
                fill!(work.edge, 0.0)
                for s in 1:pieces, j in eachindex(work.nodes)
                    θ = muladd(span, (s-1) + work.nodes[j], lo)
                    da = r*(center-alpha + scale*sinh(θ))
                    Δ = across_u ? (db,da) : (da,db)
                    sk = _curved_gl_near_eval(g,t,Δ,kernel,normal)
                    sa = _barycentric!(work.lu, along.x, along.bw, alpha + da)
                    wa = span*scale*cosh(θ)*work.weights[j]*sk/sa
                    @simd for a in 1:p
                        work.edge[a] += wa*work.lu[a]
                    end
                end
                for a in 1:p
                    offset = (a-1)*p
                    if across_u
                        z = wb*work.lv[a]
                        @simd for b in 1:p
                            row[offset+b] += z*work.edge[b]
                        end
                    else
                        z = wb*work.edge[a]
                        @simd for b in 1:p
                            row[offset+b] += z*work.lv[b]
                        end
                    end
                end
            end
        end
    end
    return row
end

"""
    _curved_gl_near_row!(row, g, work, target, Val(:sl))
    _curved_gl_near_row!(row, g, work, target, Val(:dt))

Integrate the raw cardinal row on a GL surrogate. For off-chart targets,
check the quadrature order and the widths of the dyadic strips separately.
An explicitly placed on-chart target uses a Duffy fan. The output and
workspace are overwritten.
"""
function _curved_gl_near_row!(row::AbstractVector{Float64}, g::_CurvedSurrogate,
                              work::_CurvedGLNearWorkspace, t::_CurvedGLNearTarget,
                              kernel::Union{Val{:sl}, Val{:dt}})
    Base.require_one_based_indexing(row)
    length(row) == length(work.lu)*length(work.lv) || throw(DimensionMismatch("curved near row length"))
    max(size(g.coeffs)...,size(g.cu,2),size(g.cv,2)) <= size(work.pos,1) ||
        throw(DimensionMismatch("curved near workspace geometry degree"))
    if !t.chart_anchored && (_curved_gl_near_has_position(t) || t.check_foot)
        panel = work.panel
        panel !== nothing && panel.lpoints === g.source_lpoints || _curved_gl_near_reject_unanchored()
        t = _curved_gl_near_anchor_target(panel,g,t)
    end
    on = all(iszero,t.w)
    _curved_gl_near_validate_target(g,t,kernel)
    fill!(row, 0.0)
    normal = t.normal_at_foot ? Val(true) : Val(false)
    on ? _curved_gl_near_fan!(row,g,work,t,kernel,normal) :
         _curved_gl_near_certified_strips!(row,g,work,t,kernel)
    return _curved_near_check_rows(row,work.panel === nothing ? g : work.panel,t)
end
