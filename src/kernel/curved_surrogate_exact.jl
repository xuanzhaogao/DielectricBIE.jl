using QuadGK: quadgk

# Direct original-chart geometry shared by the exact curved rules.
struct _CurvedExactTarget{T}
    c::NTuple{2,T}
    x::NTuple{3,T}
    w::NTuple{3,T}
    n::NTuple{3,T}
    on::Bool
end

function _curved_exact_target(panel, c, x, n, on::Val; xlow=(0.0,0.0,0.0))
    if _surrogate_sample_type(panel) === BigFloat
        target = try
            _curved_exact_target(panel, c, x, xlow, n, on, BigFloat)
        catch err
            _surrogate_chart_error(err) || rethrow()
            nothing
        end
        target === nothing || return target
    end
    return _curved_exact_target(panel, c, x, xlow, n, on, Float64)
end

function _curved_exact_target(panel, c, x, xlow, n, ::Val{On}, ::Type{T}) where {On,T}
    foot = Tuple(T.(c))
    origin = Tuple(T.(panel.lmap(foot...)))
    if On
        # Differentiate the lifted map itself when available. A stored
        # Float64 normal leaves an artificial first-order Dᵀ singularity.
        yu, yv = if T === BigFloat
            _map_derivative(u -> panel.lmap(u,foot[2]),foot[1]),
                _map_derivative(v -> panel.lmap(foot[1],v),foot[2])
        else
            _surrogate_fit_tangents(panel,foot...)
        end
        cross = _cross3(yu,yv)
        sign = panel.flip ? -one(T) : one(T)
        normal = Tuple((sign/_norm3(cross)) .* cross)
        _dot3(normal,n) < 0 && (normal = .-normal)
        return _CurvedExactTarget(foot, origin, ntuple(_ -> zero(T), Val(3)), normal, true)
    end
    xh,xl = Tuple(T.(x)),Tuple(T.(xlow))
    # The Float64 displacement still uses the low part even when the
    # sum in x rounds it away.
    return _CurvedExactTarget(foot, xh .+ xl, (xh .- origin) .+ xl, Tuple(T.(n)), false)
end

const _CURVED_EXACT_FOOT_REPAIRS = Threads.Atomic{Int}(0)
const _CURVED_EXACT_FOOT_REPAIR_FAILURES = Threads.Atomic{Int}(0)

_curved_exact_foot_repairs() = _CURVED_EXACT_FOOT_REPAIRS[]
_curved_exact_foot_repair_failures() = _CURVED_EXACT_FOOT_REPAIR_FAILURES[]

@inline function _curved_exact_foot_stationary(u,w,tangent,tol)
    e = _dot3(w,tangent)
    allowed = tol*_norm3(tangent)
    isfinite(e) && isfinite(allowed) || return false
    # At either endpoint only the inward parameter direction is feasible.
    return u == 0 ? e <= allowed : u == 1 ? e >= -allowed : abs(e) <= allowed
end

function _curved_exact_foot_stationary(panel,target)
    c = Tuple(Float64.(target.c))
    yu,yv = _surrogate_fit_tangents(panel,c...)
    # Either rounded parameter can move the residual along either tangent.
    foot_resolution = max(eps(c[1])*_norm3(yu),eps(c[2])*_norm3(yv))
    tol = max(1e-6*_norm3(target.w),16foot_resolution)
    return _curved_exact_foot_stationary(c[1],target.w,yu,tol) &&
           _curved_exact_foot_stationary(c[2],target.w,yv,tol)
end

function _curved_exact_polish_foot(panel,target::_CurvedExactTarget{BigFloat},xh,xl,n)
    # The Float64 search can stop several parameter ulps early when the
    # chart position has already rounded. Minimize the distance model
    # with the original-chart residual, then check the rounded foot.
    for _ in 1:3
        yu,yv = _surrogate_fit_tangents(panel,target.c...)
        all(isfinite,yu) && all(isfinite,yv) || return nothing
        c = Float64.(_curved_gl_near_foot_step(target.c,target.w,yu,yv))
        c == target.c && return nothing
        next = _curved_exact_target(panel,c,xh,xl,n,Val(false),BigFloat)
        _dot3(next.w,next.w) <= _dot3(target.w,target.w) || return nothing
        _curved_exact_foot_stationary(panel,next) && return next
        target = next
    end
    return nothing
end

function _curved_exact_near_target(panel,foot,x,n,xlow;closest=_curved_closest)
    xh,xl = Tuple(Float64.(x)),Tuple(Float64.(xlow))
    normal = Tuple(Float64.(n))
    if foot !== nothing
        c = Tuple(Float64.(foot))
        all(t -> 0.0 <= t <= 1.0,c) || throw(ArgumentError("exact near foot must be inside the parameter square"))
        target = _curved_exact_target(panel,c,xh,normal,Val(false);xlow=xl)
        _curved_exact_foot_stationary(panel,target) && return target
        Threads.atomic_add!(_CURVED_EXACT_FOOT_REPAIRS,1)
    end
    u,v,_ = closest(panel,xh .+ xl)
    target = _curved_exact_target(panel,(u,v),xh,normal,Val(false);xlow=xl)
    _curved_exact_foot_stationary(panel,target) && return target
    if closest === _curved_closest && target isa _CurvedExactTarget{BigFloat}
        polished = try
            _curved_exact_polish_foot(panel,target,xh,xl,normal)
        catch err
            _surrogate_chart_error(err) || rethrow()
            nothing
        end
        polished === nothing || return polished
    end
    Threads.atomic_add!(_CURVED_EXACT_FOOT_REPAIR_FAILURES,1)
    error("exact curved near row could not verify a stationary foot at $(target.c) for $(_curved_near_source(panel)), target $(target.x)")
end

@inline function _curved_exact_displacement(panel, target::_CurvedExactTarget{BigFloat}, Δ, ::Val{K}) where K
    y = panel.lmap(target.c[1]+Δ[1],target.c[2]+Δ[2])
    d = target.x .- y
    nd = K === :dt ? Float64(_dot3(target.n,d)) : 0.0
    return Tuple(Float64.(d)), nd
end

function _curved_exact_displacement(panel, target::_CurvedExactTarget{Float64}, Δ, ::Val{K}) where K
    if max(abs(Δ[1]),abs(Δ[2])) <= 0.25
        if K === :dt && target.on
            step, nd = _curved_exact_float_normal_step(panel,target.c,Δ,target.n)
            return .-step, -nd
        end
        d = target.w .- _curved_exact_float_step(panel,target.c,Δ)
        return Tuple(d), K === :dt ? _dot3(target.n,d) : 0.0
    end
    d = target.x .- panel.lmap(target.c[1]+Δ[1],target.c[2]+Δ[2])
    return Tuple(d), K === :dt ? _dot3(target.n,d) : 0.0
end

function _curved_exact_float_step(panel,c,Δ)
    integral, _ = quadgk(0.0,1.0;rtol=16eps(Float64)) do s
        yu,yv = _surrogate_fit_tangents(panel,c[1]+s*Δ[1],c[2]+s*Δ[2])
        SVector(ntuple(i -> yu[i]*Δ[1]+yv[i]*Δ[2],Val(3)))
    end
    return Tuple(integral)
end

function _curved_exact_float_normal_step(panel,c,Δ,n)
    yu0,yv0 = _surrogate_fit_tangents(panel,c...)
    scale = max(_norm3(yu0),_norm3(yv0))*sum(abs2,Δ)
    atol = 4eps(Float64)*scale
    nd, _ = try
        quadgk(s -> (1-s)*_curved_nd2(panel,c,Δ,n,s),0.0,1.0;rtol=16eps(Float64),atol)
    catch err
        _surrogate_chart_error(err) || rethrow()
        # Integrate the change from the foot tangent when the tangent
        # callback accepts Float64 but cannot be differentiated by AD.
        quadgk(0.0,1.0;rtol=16eps(Float64),atol) do s
            yu,yv = _surrogate_fit_tangents(panel,c[1]+s*Δ[1],c[2]+s*Δ[2])
            _dot3(n,yu .- yu0)*Δ[1]+_dot3(n,yv .- yv0)*Δ[2]
        end
    end
    return _curved_exact_float_step(panel,c,Δ), nd
end

struct _CurvedGLExactWork
    ru::TensorRule1D
    rv::TensorRule1D
    along::Vector{Float64}
    across::Vector{Float64}
    edge::Vector{Float64}
    comparison::Vector{Float64}
    rules::Dict{Int,Tuple{Vector{Float64},Vector{Float64}}}
end

function _CurvedGLExactWork(panel)
    pu,pv = length(panel.ru.x),length(panel.rv.x)
    p = max(pu,pv)
    return _CurvedGLExactWork(panel.ru,panel.rv,zeros(p),zeros(p),zeros(p),zeros(pu*pv),Dict())
end

# Peel expanding radial intervals from the target-distance scale. Each
# triangle covers its entire radial parameter from zero to one.
function _curved_gl_exact_radii(gap,ray_scale)
    cuts = [0.0]
    if gap > 0 && ray_scale > gap
        t = max(gap/ray_scale,eps(Float64))
        while t < 0.5
            push!(cuts,t)
            t *= 2
        end
    end
    push!(cuts,1.0)
    return cuts
end

function _curved_gl_exact_triangle(alpha,beta,ya,yb,side,gap)
    ray_scale = max(_norm3((-alpha).*ya .+ side.*yb),
                    _norm3((1-alpha).*ya .+ side.*yb))
    cuts = _curved_gl_exact_radii(gap,ray_scale)
    # Use the same tangent-plane sinh angular coordinate as the GL fan.
    speed2 = _dot3(ya,ya)
    if speed2 > 0
        center = clamp(alpha-side*_dot3(ya,yb)/speed2,0.0,1.0)
        scale = _norm3((center-alpha).*ya .+ side.*yb)/sqrt(speed2)
        # Off the panel the physical gap also regularizes the angular
        # denominator, even on a triangle with a nearly zero-width side.
        scale = max(scale,gap/sqrt(speed2))
        if scale > 0 && isfinite(scale)
            lo,hi = asinh(-center/scale),asinh((1-center)/scale)
            return (alpha,beta,side,center,scale,lo,hi,cuts)
        end
    end
    return (alpha,beta,side,0.0,0.0,0.0,1.0,cuts)
end

function _curved_gl_exact_triangles(panel,target)
    c = Float64.(target.c)
    yu,yv = _surrogate_fit_tangents(panel,c...)
    gap = _norm3(Float64.(target.w))
    return (_curved_gl_exact_triangle(c[1],c[2],yu,yv,-c[2],gap),
            _curved_gl_exact_triangle(c[2],c[1],yv,yu,-c[1],gap),
            _curved_gl_exact_triangle(c[1],c[2],yu,yv,1-c[2],gap),
            _curved_gl_exact_triangle(c[2],c[1],yv,yu,1-c[1],gap))
end

@inline function _curved_exact_value(panel,target,c,Δ,kernel::Val{K}) where K
    y_u,y_v = _surrogate_fit_tangents(panel,c[1]+Δ[1],c[2]+Δ[2])
    measure = _norm3(_cross3(y_u,y_v))
    d,nd = _curved_exact_displacement(panel,target,Δ,kernel)
    r2 = _dot3(d,d)
    value = measure/(4π*sqrt(r2))
    return K === :dt ? value*nd/r2 : value
end

function _curved_gl_exact_integrate!(row,panel,target,triangles,work,kernel,nr,na,sr,sa)
    c = Float64.(target.c)
    zr,wr = get!(() -> _curved_gl_near_gauss01(nr),work.rules,nr)
    za,wa = get!(() -> _curved_gl_near_gauss01(na),work.rules,na)
    pu,pv = length(panel.ru.x),length(panel.rv.x)
    fill!(row,0.0)
    for (k,triangle) in enumerate(triangles)
        alpha,beta,side,center,scale,lo,hi,cuts = triangle
        iszero(side) && continue
        swap = iseven(k)
        along,across = swap ? (panel.rv,panel.ru) : (panel.ru,panel.rv)
        pa,pb = length(along.x),length(across.x)
        l_a,l_b = view(work.along,1:pa),view(work.across,1:pb)
        pieces = max(1,ceil(Int,(hi-lo)/1.5))*sa
        width_a = (hi-lo)/pieces
        for interval in 1:length(cuts)-1
            width_r = (cuts[interval+1]-cuts[interval])/sr
            for ir in 1:sr, i in eachindex(zr)
                r = muladd(width_r,(ir-1)+zr[i],cuts[interval])
                db = r*side
                sb = _barycentric!(l_b,across.x,across.bw,beta+db)
                jac_r = r*abs(side)*width_r*wr[i]/sb
                fill!(work.edge,0.0)
                for ia in 1:pieces, j in eachindex(za)
                    t = muladd(width_a,(ia-1)+za[j],lo)
                    a,derivative = iszero(scale) ? (t,1.0) :
                        (muladd(scale,sinh(t),center),scale*cosh(t))
                    da = r*(a-alpha)
                    Δ = swap ? (db,da) : (da,db)
                    value = _curved_exact_value(panel,target,c,Δ,kernel)
                    s_a = _barycentric!(l_a,along.x,along.bw,alpha+da)
                    weight = value*derivative*width_a*wa[j]/s_a
                    @inbounds @simd for a in 1:pa
                        work.edge[a] = muladd(weight,l_a[a],work.edge[a])
                    end
                end
                @inbounds for a in 1:pu
                    @simd for b in 1:pv
                        e,l = swap ? (work.edge[b],l_b[a]) : (work.edge[a],l_b[b])
                        index = (a-1)*pv+b
                        row[index] = muladd(jac_r*l,e,row[index])
                    end
                end
            end
        end
    end
    return row
end

function _curved_gl_exact_error!(row,panel,target,triangles,work,kernel,nr,na,sr,sa)
    comparison = work.comparison
    _curved_gl_exact_integrate!(comparison,panel,target,triangles,work,kernel,nr,na,sr,sa)
    return sum(i -> abs(comparison[i]-row[i]),eachindex(row))
end

const _CURVED_GL_EXACT_COMPOSITE_EXITS = Threads.Atomic{Int}(0)

_curved_gl_exact_composite_exits() = _CURVED_GL_EXACT_COMPOSITE_EXITS[]

function _curved_gl_exact_row!(row, panel, target, kernel, work)
    _curved_gl_exact_row!(row, panel, target, kernel, work, Val(false))
    return row
end

function _curved_gl_exact_row!(row, panel, target, kernel::Val{K}, work, ::Val{Checked},
                               exits = _CURVED_GL_EXACT_COMPOSITE_EXITS) where {K, Checked}
    Base.require_one_based_indexing(row)
    length(row) == length(panel.points) || throw(DimensionMismatch("a curved GL row must contain every cardinal"))
    K in (:sl,:dt) || throw(ArgumentError("kernel must be :sl or :dt"))
    triangles = _curved_gl_exact_triangles(panel,target)
    p = max(length(panel.ru.x),length(panel.rv.x))
    nr,na = p+16,max(20,p+8)
    sr,sa = 1,1
    while sr <= 4 && sa <= 4
        _curved_gl_exact_integrate!(row,panel,target,triangles,work,kernel,nr,na,sr,sa)
        scale = sum(abs,row)
        tolerance = _CURVED_GL_SELF_AGREEMENT*scale
        if K === :dt && scale < sqrt(eps(Float64))
            diameter = _curved_diam(panel,0.0,1.0,0.0,1.0)
            _curved_gl_exact_integrate!(work.comparison,panel,target,triangles,work,Val(:sl),nr,na,sr,sa)
            tolerance = max(tolerance, 4eps(Float64)*sum(abs,work.comparison)/diameter)
        end
        # Hold the other direction and both width sets fixed for each
        # order comparison. Then refine each width in isolation.
        allowed = tolerance/4
        if !(_curved_gl_exact_error!(row,panel,target,triangles,work,kernel,nr-8,na,sr,sa) <= allowed)
            nr < 64 ? (nr = min(nr+8,64)) : (sr *= 2)
            continue
        end
        if !(_curved_gl_exact_error!(row,panel,target,triangles,work,kernel,nr,na-8,sr,sa) <= allowed)
            na < 64 ? (na = min(na+8,64)) : (sa *= 2)
            continue
        end
        if !(_curved_gl_exact_error!(row,panel,target,triangles,work,kernel,nr,na,2sr,sa) <= allowed)
            sr *= 2
            continue
        end
        if !(_curved_gl_exact_error!(row,panel,target,triangles,work,kernel,nr,na,sr,2sa) <= allowed)
            sa *= 2
            continue
        end
        Checked && !all(isfinite,row) && return false
        _curved_near_check_rows(row,panel,target.x)
        return true
    end
    # Retain a finer composite Duffy row when consecutive estimates
    # cannot be distinguished at the requested numerical tolerance.
    # A caller with its own checked fallback needs only the outcome.
    Checked && return false
    Threads.atomic_add!(exits,1)
    _curved_gl_exact_integrate!(row,panel,target,triangles,work,kernel,
                                max(nr,56),max(na,48),max(sr,4),max(sa,4))
    _curved_near_check_rows(row,panel,target.x)
    return false
end

function _curved_gl_exact_self_target(panel,node)
    checkbounds(panel.points,node)
    pv = length(panel.rv.x)
    c = (panel.ru.x[cld(node,pv)],panel.rv.x[mod1(node,pv)])
    return _curved_exact_target(panel,c,nothing,panel.normals[node],Val(true))
end

"""
Fill one u-major cardinal row at the GL source node `node` on the original chart.
The adaptive rule has an absolute stopping floor. For very weak Dᵀ rows
this floor can be larger than a relative action tolerance scaled by the row.
"""
function _curved_gl_exact_self_row!(row,panel::CurvedPanel,node::Int,kernel::Val,
                                    exits = _CURVED_GL_EXACT_COMPOSITE_EXITS)
    _curved_gl_exact_row!(row,panel,_curved_gl_exact_self_target(panel,node),kernel,
                          _CurvedGLExactWork(panel),Val(false),exits)
    return row
end

"""Fill cardinal-major columns at the source nodes `nodes` on the original GL chart."""
function _curved_gl_exact_self_rows!(rows,panel::CurvedPanel,nodes::AbstractVector{<:Integer},kernel::Val,
                                     exits = _CURVED_GL_EXACT_COMPOSITE_EXITS)
    n = length(panel.points)
    _curved_gl_self_check_rows(rows,n,length(nodes))
    for node in nodes
        checkbounds(panel.points,node)
    end
    work = _CurvedGLExactWork(panel)
    for (column,node) in enumerate(nodes)
        target = _curved_gl_exact_self_target(panel,Int(node))
        _curved_gl_exact_row!(view(rows,:,column),panel,target,kernel,work,Val(false),exits)
    end
    return rows
end

"""Fill a raw GL row for an anchor-relative target given as `x + xlow`."""
function _curved_gl_exact_near_row!(row,panel::CurvedPanel,x,normal,kernel::Val; xlow=(0.0,0.0,0.0))
    return _curved_gl_exact_near_row!(row,panel,_CurvedGLExactWork(panel),nothing,x,normal,kernel;xlow)
end

"""
Reuse one GL workspace and an original-chart foot. The caller supplies
the nearest foot when known. Pass `nothing` to search the chart. A
supplied foot that fails constrained stationarity is repaired once.
Failure to verify stationarity throws before foot-graded quadrature.
"""
function _curved_gl_exact_near_row!(row,panel::CurvedPanel,work::_CurvedGLExactWork,foot,x,normal,
                                   kernel::Val; xlow=(0.0,0.0,0.0), closest=_curved_closest)
    work.ru === panel.ru && work.rv === panel.rv ||
        throw(ArgumentError("exact GL workspace needs the source density rules"))
    target = _curved_exact_near_target(panel,foot,x,normal,xlow;closest)
    if all(iszero,target.w)
        c = Tuple(Float64.(target.c))
        target = _curved_exact_target(panel,c,nothing,Tuple(Float64.(normal)),Val(true))
    end
    return _curved_gl_exact_row!(row,panel,target,kernel,work)
end
