# Targets and tensor-product quadrature for GL sources. All offsets are in
# the source's anchor frame and the output uses the panel's v-fast ordering.

struct _CurvedGLNearTarget
    c::NTuple{2, Float64}
    w::NTuple{3, Float64}
    n::NTuple{3, Float64}
    normal_at_foot::Bool

    function _CurvedGLNearTarget(c, w, n=(0.0, 0.0, 0.0); normal_at_foot::Bool=false)
        all(t -> 0 <= t <= 1, c) || throw(ArgumentError("near target foot is outside the parameter square"))
        all(isfinite, w) && all(isfinite, n) || throw(ArgumentError("nonfinite near target"))
        return new(NTuple{2, Float64}(c), NTuple{3, Float64}(w), NTuple{3, Float64}(n), normal_at_foot)
    end
end

# Minimize the Gauss–Newton model on the square. If the unconstrained
# minimum is infeasible the constrained minimum is on one of four edges.
function _curved_gl_near_foot_step(c, w, yu, yv)
    a, b, d = _dot3(yu,yu), _dot3(yu,yv), _dot3(yv,yv)
    e, f = _dot3(yu,w), _dot3(yv,w)
    det = muladd(a,d,-b*b)
    if det > 0
        u, v = c[1] + (d*e - b*f)/det, c[2] + (a*f - b*e)/det
        0 <= u <= 1 && 0 <= v <= 1 && return (u,v)
    end
    best, err = c, _dot3(w,w)
    for u in (0.0, 1.0)
        du = u - c[1]
        v = d > 0 ? clamp(c[2] + (f - b*du)/d, 0.0, 1.0) : c[2]
        r = w .- du .* yu .- (v - c[2]) .* yv
        r2 = _dot3(r,r)
        if r2 < err
            best, err = (u,v), r2
        end
    end
    for v in (0.0, 1.0)
        dv = v - c[2]
        u = a > 0 ? clamp(c[1] + (e - b*dv)/a, 0.0, 1.0) : c[1]
        r = w .- (u - c[1]) .* yu .- dv .* yv
        r2 = _dot3(r,r)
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

Supply a foot c in the parameter square and displacement w = x-y(c)
in the source's frame, or place a physical position x on the surrogate
g. An owner pair (panel,node) uses its anchor and local node instead of
its rounded global position. An explicit w preserves small prescribed
offsets or offsets computed from higher-precision chart coordinates. Set
normal_at_foot=true only when n is normal to the exact chart at c.
At zero offset Dᵀ requires this certificate. The normal can be omitted for SL.
"""
function _CurvedGLNearTarget(g::_CurvedSurrogate, x, n=(0.0, 0.0, 0.0); owner=nothing)
    xh, xl = if owner === nothing
        let parts = _two_sum.(NTuple{3, Float64}(x), .-g.anchor)
            map(first, parts), map(last, parts)
        end
    else
        Q, j = owner
        _side_point_dd(Q.anchor, Q.lpoints[j], -1.0, g.anchor)
    end
    c = _curved_gl_near_foot(g, xh, xl)
    return _CurvedGLNearTarget(c, _curved_gl_near_offset(g, c, xh, xl), n)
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
    moment::Matrix{Float64}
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
end

function _curved_gl_near_gauss01(order)
    z, w = gausslegendre(order)
    return (z .+ 1) ./ 2, w ./ 2
end

"""
    _CurvedGLNearWorkspace(panel; order=max(18,p+10), radial_order=p+16, max_degree=48)

Cache Gauss rules and reserve the separable density stencil and contraction
buffers. Use one workspace per concurrent row stream with the same rules.
Increase the orders independently for quadrature refinement checks.
The workspace accommodates surrogates up to max_degree in each coordinate.
"""
function _CurvedGLNearWorkspace(panel::CurvedPanel;
                                order::Int=max(18, length(panel.ru.x)+10),
                                radial_order::Int=length(panel.ru.x)+16, max_degree::Int=48)
    ru, rv = panel.ru, panel.rv
    p = length(ru.x)
    is_gl_panel(panel) && ru.pw == rv.pw == 0 && length(rv.x) == p ||
        throw(ArgumentError("curved near rows require a square unweighted GL density rule"))
    min(order, radial_order) >= p || throw(ArgumentError("near Gauss orders must be at least the density order"))
    max_degree >= 0 || throw(ArgumentError("negative near geometry degree"))
    z, w = _curved_gl_near_gauss01(order)
    r, wr = _curved_gl_near_gauss01(radial_order)
    lanes = _CURVED_SELF_LANES
    padded = lanes*cld(order, lanes)
    m = max_degree + 1
    return _CurvedGLNearWorkspace(ru,rv,z,w,r,wr,zeros(padded),zeros(padded),
                                  zeros(order,p),zeros(padded,p),zeros(padded),zeros(p,order),
                                  zeros(p),zeros(p),zeros(p),zeros(_CurvedCoeff,m,padded),
                                  zeros(_CurvedCoeff,m,padded),zeros(m,padded),
                                  zeros(_CurvedCoeff,m,padded),zeros(_CurvedCoeff,m,padded),
                                  zeros(_CurvedCoeff,m+1),zeros(m+1))
end

function _curved_gl_near_axis!(d, basis, L, rule, work, c, (a,b))
    scale = b - a
    @inbounds for l in eachindex(work.nodes)
        h = muladd(scale, work.nodes[l], a)
        d[l] = h
        s = _barycentric!(L, rule.x, rule.bw, c + h)
        weight = abs(scale)*work.weights[l]/s
        @simd for i in eachindex(L)
            basis[l,i] = weight*L[i]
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
        kval = @. (1/(4π))*sqrt(jac2)/sqrt(r2)
        if K === :dt
            a2 = _surrogate_cheb_lanes(work.normal_second,m2,0,z)
            nd = @. muladd(-h*h,a2,muladd(-h/2,mixed,offset))
            kval = @. kval*nd/r2
        end
        for k in 1:_CURVED_SELF_LANES
            work.kernel[j+k-1] = kval[k]
        end
    end
    return nothing
end

function _curved_gl_near_rectangle!(row,g,work,t,u,v,prev_u,prev_v,x,y,wn,nu,nv,kernel)
    if u != prev_u
        _curved_gl_near_axis!(work.du,work.bu,work.lu,work.ru,work,t.c[1],u)
        _curved_gl_near_slices_u!(work,g,t,x,kernel)
    end
    v == prev_v || _curved_gl_near_axis!(work.dv,work.bv,work.lv,work.rv,work,t.c[2],v)
    p = length(work.lu)
    @inbounds for i in eachindex(work.nodes)
        _curved_gl_near_kernel_column!(work,g,t,i,y,wn,nu,nv,kernel)
        # First contract along v, its quadrature index is contiguous.
        for b in 1:p
            z = 0.0
            @simd for j in eachindex(work.dv)
                z += work.kernel[j]*work.bv[j,b]
            end
            work.moment[b,i] = z
        end
    end
    @inbounds for a in 1:p
        offset = (a-1)*p
        for i in eachindex(work.nodes)
            s = work.bu[i,a]
            @simd for b in 1:p
                row[offset+b] += s*work.moment[b,i]
            end
        end
    end
    return nothing
end

function _curved_gl_near_strips!(row, g, work, t, kernel, normal,
                                 bounds=(0.0,1.0,0.0,1.0))
    yu, yv = _curved_surrogate_tangents(g,t.c)
    x, y = _surrogate_coordinate.(t.c)
    wn = _dot3(t.n,t.w)
    # Use the position polynomial's tangents in the displacement identity,
    # including when the separately fitted metric has its own coefficients.
    nu = nv = 0.0
    if kernel isa Val{:dt} && normal isa Val{false}
        nu = _dot3(t.n,_surrogate_jet(g,t.c,(1.0,0.0)).linear)
        nv = _dot3(t.n,_surrogate_jet(g,t.c,(0.0,1.0)).linear)
    end
    # The diameter floor accounts for vanishing tangents at polar edges.
    su = max(_norm3(yu), g.diameter/4)
    sv = max(_norm3(yv), g.diameter/4)
    gap = _norm3(t.w)
    prev_u = prev_v = (NaN, NaN)
    u0, u1, v0, v1 = bounds
    for us in (u0-t.c[1], u1-t.c[1]), vs in (v0-t.c[2], v1-t.c[2])
        (iszero(us) || iszero(vs)) && continue
        u, v = us, vs
        # Peel the outer half of the longer metric side. The two directions
        # alternate once the sides have become comparable.
        while max(abs(u)*su, abs(v)*sv) > gap
            if abs(u)*su >= abs(v)*sv
                iu, iv = (u/2,u), (0.0,v)
                u /= 2
            else
                iu, iv = (0.0,u), (v/2,v)
                v /= 2
            end
            _curved_gl_near_rectangle!(row,g,work,t,iu,iv,prev_u,prev_v,x,y,wn,nu,nv,kernel)
            prev_u, prev_v = iu, iv
        end
        iu, iv = (0.0,u), (0.0,v)
        _curved_gl_near_rectangle!(row,g,work,t,iu,iv,prev_u,prev_v,x,y,wn,nu,nv,kernel)
        prev_u, prev_v = iu, iv
    end
    return row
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

Integrate the raw cardinal row on a GL surrogate. Close off-chart targets
use four rectangles split into dyadic strips. An explicitly placed on-chart
target uses a Duffy fan. The output and workspace are overwritten.
"""
function _curved_gl_near_row!(row::AbstractVector{Float64}, g::_CurvedSurrogate,
                              work::_CurvedGLNearWorkspace, t::_CurvedGLNearTarget,
                              kernel::Union{Val{:sl}, Val{:dt}})
    Base.require_one_based_indexing(row)
    length(row) == length(work.lu)*length(work.lv) || throw(DimensionMismatch("curved near row length"))
    max(size(g.coeffs)...,size(g.cu,2),size(g.cv,2)) <= size(work.pos,1) ||
        throw(DimensionMismatch("curved near workspace geometry degree"))
    on = all(iszero,t.w)
    if kernel isa Val{:dt}
        all(iszero,t.n) && throw(ArgumentError("curved near Dᵀ requires a target normal"))
        on && !t.normal_at_foot && throw(ArgumentError("on-chart Dᵀ requires a normal at the foot"))
    end
    fill!(row, 0.0)
    normal = t.normal_at_foot ? Val(true) : Val(false)
    return on ? _curved_gl_near_fan!(row,g,work,t,kernel,normal) :
                _curved_gl_near_strips!(row,g,work,t,kernel,normal)
end
