# Omission concerns the original chart and its native node rule.
struct _CurvedGLOmissionRegion
    center::_CurvedCoeff
    radius2::Float64
end

@inline _curved_gl_omits(::Nothing, x) = false

@inline function _curved_gl_omits(region::_CurvedGLOmissionRegion, x)
    c = region.center
    r2 = (x[1]-c[1])^2 + (x[2]-c[2])^2 + (x[3]-c[3])^2
    return isfinite(r2) && r2 > region.radius2
end

const _CURVED_OMISSION_RADII = (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 16.0, 24.0, 32.0)

struct _CurvedGLOmissionRule
    rule::TensorRule1D
    mass::Float64
    mode_weight::Float64
    modes::Matrix{Float64}
    low_errors::NTuple{2,Float64}
    errors::NTuple{length(_CURVED_OMISSION_RADII),NTuple{2,Float64}}
end

const _CURVED_OMISSION_RULES = Dict{Int,_CurvedGLOmissionRule}()
const _CURVED_OMISSION_RULE_LOCK = ReentrantLock()

function _curved_omission_legendre_chebyshev(p)
    C = zeros(BigFloat,p,p)
    C[1,1] = 1
    C[2,2] = 1
    for n in 1:p-2
        C[:,n+2] .= -(big(n)/(n+1)) .* view(C,:,n)
        scale = big(2n+1)/(2(n+1))
        for k in 0:n
            value = scale*C[k+1,n+1]
            C[k+2,n+2] += value
            C[abs(k-1)+1,n+2] += value
        end
    end
    return C
end

_curved_omission_chebyshev_integral(k) = isodd(k) ? zero(BigFloat) : inv(BigFloat(1-k^2))

function _curved_omission_rule(p)
    rule = gl_tensor_rule(p)
    x,w = 2 .* BigFloat.(rule.x) .- 1, BigFloat.(rule.w)
    T = ones(BigFloat,p,2p)
    T[:,2] .= x
    for k in 2:2p-1
        T[:,k+1] .= 2 .* x .* view(T,:,k) .- view(T,:,k-1)
    end
    C = _curved_omission_legendre_chebyshev(p)
    P = view(T,:,1:p)*C
    observed = transpose(P)*(w .* T)
    defects = zeros(Float64,p,2p)
    # Include the low-mode defects of the stored nodes and weights.
    guard = BigFloat(2)^(-70)
    integrals = [_curved_omission_chebyshev_integral(k) for k in 0:3p-2]
    for m in 0:p-1, k in 0:2p-1
        exact = sum(C[l+1,m+1]*(integrals[l+k+1]+integrals[abs(l-k)+1])/2 for l in 0:m)
        defects[m+1,k+1] = nextfloat(Float64(abs(observed[m+1,k+1]-exact)+guard))
    end

    # The weighted Legendre matrix bounds the Legendre coefficients
    # of the interpolant of arbitrary cardinal data.
    V = P .* transpose(sqrt.(BigFloat.(1:2:2p-1)))
    residual = transpose(V)*(w .* V)-I
    gram_ok = maximum(sum(abs,residual;dims=2)) < 0.01

    # On each reflected rectangle, the corner average of |n·(x-y)|
    # dominates the mean and the two centered linear terms separately.
    reflected = [min(w[i]*abs(P[i,k+1]),w[p+1-i]*abs(P[p+1-i,k+1]))
                 for i in 1:p÷2, k in 0:p÷2]
    width = [(x[p+1-i]-x[i])/2 for i in 1:p÷2]
    offset = [abs(x[p+1-i]+x[i])/2 for i in 1:p÷2]
    mode_weight = minimum(Iterators.product(1:p÷2+1,1:p÷2+1)) do (m,n)
        sum(4reflected[i,m]*reflected[j,n]/(1+(1+offset[i])/width[i]+(1+offset[j])/width[j])
            for i in eachindex(width), j in eachindex(width))
    end
    mass = nextfloat(Float64(sum(w)))
    scale = 1+mass
    # Bound stored-rule roundoff on the first ellipse. Using the larger
    # trial ellipse for low-degree coefficients needlessly raises this floor.
    rho0 = first(_CURVED_OMISSION_RADII)
    low(m) = defects[m+1,1] + 2sum(defects[m+1,k+1]*rho0^-k for k in 1:2p-m-1)
    low_errors = (nextfloat(scale*maximum(low,0:p÷2)),
                  gram_ok ? nextfloat(scale*4p^2*maximum(low,0:p-1)) : Inf)
    errors = map(_CURVED_OMISSION_RADII) do rho
        # Expand the kernel alone. The first 2p-m Chebyshev terms of
        # kernel × P_m are within the ideal Gaussian exactness range.
        bound(m) = 2(1+mass)*rho^(-(2p-m))/(1-inv(rho))
        mode = scale*maximum(bound,0:p÷2)
        cardinal = gram_ok ? scale*4p^2*maximum(bound,0:p-1) : Inf
        (nextfloat(mode),nextfloat(cardinal))
    end
    modes = Float64.(view(P,:,1:p÷2+1))
    return _CurvedGLOmissionRule(rule,mass,prevfloat(Float64(mode_weight)),modes,low_errors,errors)
end

function _curved_omission_rule_data(panel)
    p = length(panel.ru.x)
    2 <= p <= 32 && length(panel.rv.x) == p && precision(BigFloat) >= 128 || return nothing
    all(r -> r.pw == 0 && length(r.segs) == 1 && r.segs[1] == (0.0,1.0),
        (panel.ru,panel.rv)) || return nothing
    data = lock(_CURVED_OMISSION_RULE_LOCK) do
        get!(() -> _curved_omission_rule(p), _CURVED_OMISSION_RULES, p)
    end
    all(r -> r.x == data.rule.x && r.w == data.rule.w,(panel.ru,panel.rv)) || return nothing
    return data
end

function _curved_omission_affine_geometry(panel, map::_BilinearMap)
    all(iszero,map.q.C) || return nothing
    axis = findfirst(i -> iszero(map.q.A[i]) && iszero(map.q.B[i]),1:3)
    axis === nothing && return nothing
    # Read the exact polynomial from the map data before rounding the
    # coefficients. A sampled fit cannot establish an enclosure of a callback.
    u = big.(map.q.A) .* big(map.dU)
    v = big.(map.q.B) .* big(map.dV)
    u,v = map.swap ? (v,u) : (u,v)
    anchor = big.(panel.anchor)
    a,b = u ./ 2,v ./ 2
    c = anchor .+ a .+ b
    jac = _norm3(_cross3(u,v))
    jac > 0 || return nothing
    position_error = zero(BigFloat)
    weight_error = zero(BigFloat)
    p = length(panel.rv.x)
    for (i,s) in enumerate(panel.ru.x), (j,t) in enumerate(panel.rv.x)
        k = (i-1)*p+j
        y = panel.points[k]
        y[axis] == panel.anchor[axis] || return nothing
        point = anchor .+ big(s) .* u .+ big(t) .* v
        position_error = max(position_error,_norm3(big.(y).-point))
        weight = jac*big(panel.ru.w[i])*big(panel.rv.w[j])
        weight_error = max(weight_error,abs(big(panel.weights[k])/weight-1))
    end
    center = _CurvedCoeff(Float64.(c))
    shift = _norm3(big.(Tuple(center)).-c)
    small,large = minmax(_norm3(a),_norm3(b))
    return (;center, shift=nextfloat(Float64(shift)), small=nextfloat(Float64(small)),
        large=nextfloat(Float64(large)), inv_width=nextfloat(Float64(4large/jac)),
        position_error=nextfloat(Float64(position_error)), weight_error=nextfloat(Float64(weight_error)))
end

function _curved_omission_affine_radius(data, geometry, tol)
    g = geometry
    rr = g.small+g.large
    best = Inf
    for (rho,(mode,cardinal)) in zip(_CURVED_OMISSION_RADII,data.errors)
        major = (rho+inv(rho))/2
        rc = g.small+major*g.large
        # When r >= 2rc, the real part of the complex distance square
        # is at least (r-rc)^2. This also fixes the square-root branch.
        radius = max(2rc,2(rr+g.position_error))
        while radius < best && radius <= 64rr
            ratio = (radius+rr)/(radius-rc)
            analytic = major*ratio^3/data.mode_weight
            margin = radius-rr-g.position_error
            node = (data.mass^2/data.mode_weight)*((radius+rr)/margin)^3*
                (g.weight_error + (1+g.weight_error)*g.position_error*(g.inv_width+3/margin))
            base_major = (first(_CURVED_OMISSION_RADII)+inv(first(_CURVED_OMISSION_RADII)))/2
            base = base_major*((radius+rr)/(radius-g.small-base_major*g.large))^3/data.mode_weight
            lower = 1-cardinal*analytic-data.low_errors[2]*base-node
            if lower > 0 && mode*analytic+data.low_errors[1]*base+node <= 0.9tol*lower
                best = radius
                break
            end
            radius *= 1.25
        end
    end
    return nextfloat(((best+g.shift)*(1+16eps(Float64)))^2)
end

"""
    _CurvedGLOmissionEnclosure(center, real_radius, ellipses, position_error, weight_error, flat_axis)

Bounds on the original chart. On the real square, its image is inside
the ball at `center` with radius `real_radius`. Each `ellipses` entry is
`(radius, jacobian)` for the corresponding member of
`_CURVED_OMISSION_RADII`. These bound the distance from `center` and the
Jacobian magnitude on both directional ellipses, with the other axis
real. The provider must establish holomorphy there, including the
extension of the real positive Jacobian. Use `(Inf, Inf)` where that
enclosure is unavailable.

`position_error` and `weight_error` bound the discrepancy of the stored
nodes and weights from sampling that exact chart. The weight error is
relative to the stored weight. Set `flat_axis` to 1, 2 or 3 if the
chart, stored nodes and center have the same constant coordinate
there, or zero for a spatial chart.

For a spatial chart, optional `direction` and `depths` also bound the
absolute projection of the complex displacement onto the normalized
direction. This sharpens the estimate for grazing Dᵀ normals.

Optional `node_deltas` store the exact chart point minus the stored
point at each rule node, up to `delta_slack` in Euclidean norm.
These signed offsets allow cancellation in the point-rounding
contribution to each modal quadrature error.
"""
struct _CurvedGLOmissionEnclosure
    center::_CurvedCoeff
    real_radius::Float64
    ellipses::NTuple{length(_CURVED_OMISSION_RADII),NTuple{2,Float64}}
    position_error::Float64
    weight_error::Float64
    flat_axis::Int
    direction::_CurvedCoeff
    depths::NTuple{length(_CURVED_OMISSION_RADII),Float64}
    node_deltas::Union{Nothing,Vector{_CurvedCoeff}}
    delta_slack::Float64
end

function _CurvedGLOmissionEnclosure(c,r,ellipses,dy,dw,axis)
    return _CurvedGLOmissionEnclosure(c,r,ellipses,dy,dw,axis,zero(_CurvedCoeff),map(first,ellipses))
end

_CurvedGLOmissionEnclosure(c,r,ellipses,dy,dw,axis,direction,depths) =
    _CurvedGLOmissionEnclosure(c,r,ellipses,dy,dw,axis,direction,depths,nothing,0.0)

_curved_gl_omission_enclosure(panel) = nothing

function _curved_omission_projection(panel, data, enclosure, axes::NTuple{D,Int}, direction) where D
    # Bound every modal action separately. The smallest Legendre value
    # over all modes at a node gives a much weaker bound on curved charts.
    points = [SVector{D}(ntuple(i -> y[axes[i]]-enclosure.center[axes[i]],Val(D)))
              for y in panel.points]
    radius = maximum(norm,points)
    allowance = 32length(points)*eps(Float64)
    p,h = size(data.modes)
    weights = similar(panel.weights)
    deltas = enclosure.node_deltas
    deltas === nothing || length(deltas) == length(points) || return nothing
    displacements = deltas === nothing ? nothing : map(d -> norm(d)+enclosure.delta_slack,deltas)
    bound = (inverse_mass=0.0, projection=0.0, tangent=0.0, normal=0.0,
             shifted=0.0, average_error=0.0, signed_error=0.0)
    for m in 1:h, n in 1:h
        moment = zero(_CurvedCoeff)
        absolute_error = 0.0
        @inbounds for i in 1:p, j in 1:p
            k = (i-1)*p+j
            w = panel.weights[k]*data.modes[i,m]*data.modes[j,n]
            weights[k] = max(0.0,prevfloat(abs(w)*(1-4eps(Float64))))
            if deltas !== nothing
                moment = muladd(w,deltas[k],moment)
                absolute_error += abs(w)*displacements[k]
            end
        end
        mass = sum(weights)
        isfinite(mass) && mass > 0 || return nothing
        mean = sum(w*y for (w,y) in zip(weights,points))/mass
        covariance = sum(w*(y-mean)*transpose(y-mean) for (w,y) in zip(weights,points))
        determinant = det(covariance)
        isfinite(determinant) && determinant > 0 || return nothing
        M = inv(covariance)
        # For the exact zero-mean displacements z_i, sum a_i z_i n·(x-y_i)
        # equals -G*n, where G is their weighted covariance. Applying M and
        # checking its residual bounds the projected normal by the absolute
        # nodal action before the distance factor.
        matrix_norm = norm(M)
        residual = norm(I-M*covariance) + allowance*matrix_norm*mass*radius^2
        residual < 0.25 || return nothing
        largest = largest_t = largest_n = 0.0
        for y in points
            z = M*(y-mean)
            nz = dot(z,direction)
            largest = max(largest,norm(z))
            largest_t = max(largest_t,norm(z-nz*direction))
            largest_n = max(largest_n,abs(nz))
        end
        padding = allowance*matrix_norm*radius
        projection = (largest+padding)/(1-residual)*(1+allowance)
        tangent = largest_t+padding+residual*projection
        normal = largest_n+padding+residual*projection
        mean_n = dot(mean,direction)
        shifted = (norm(mean-mean_n*direction)+allowance*radius)*tangent+
                  (abs(mean_n)+allowance*radius)*normal
        average_error = deltas === nothing ? mass*enclosure.position_error : absolute_error
        signed_error = norm(moment)+mass*enclosure.delta_slack+allowance*average_error
        bound = (inverse_mass=max(bound.inverse_mass,inv(mass)*(1+allowance)),
                 projection=max(bound.projection,projection), tangent=max(bound.tangent,tangent),
                 normal=max(bound.normal,normal), shifted=max(bound.shifted,shifted),
                 average_error=max(bound.average_error,average_error*projection*(1+allowance)),
                 signed_error=max(bound.signed_error,signed_error*projection*(1+allowance)))
    end
    return bound
end

function _curved_omission_enclosed_radius(panel, data, g, tol)
    all(isfinite,g.center) && isfinite(g.real_radius) && g.real_radius > 0 &&
        isfinite(g.position_error) && g.position_error >= 0 &&
        isfinite(g.weight_error) && 0 <= g.weight_error < 1 && 0 <= g.flat_axis <= 3 &&
        isfinite(g.delta_slack) && g.delta_slack >= 0 || return Inf
    axis = g.flat_axis
    axis == 0 || all(y -> y[axis] == g.center[axis],panel.points) || return Inf
    direction_norm = norm(g.direction)
    isfinite(direction_norm) || return Inf
    direction = direction_norm > 0 ? g.direction/direction_norm : zero(_CurvedCoeff)
    projection = if axis == 0
        _curved_omission_projection(panel,data,g,(1,2,3),direction)
    else
        _curved_omission_projection(panel,data,g,axis == 1 ? (2,3) : axis == 2 ? (1,3) : (1,2),
                                     zero(SVector{2,Float64}))
    end
    projection === nothing && return Inf
    rr = g.real_radius
    native_radius = rr+g.position_error
    all(w -> isfinite(w) && w > 0,panel.weights) || return Inf
    base_radius,base_jac = first(g.ellipses)
    isfinite(base_radius) && base_radius >= rr && isfinite(base_jac) && base_jac > 0 || return Inf
    (;inverse_mass, projection, tangent, normal, shifted, average_error, signed_error) = projection
    analytic(rc,J,depth,r) = J*(inverse_mass+shifted+min(rc*projection,rc*tangent+depth*normal))*
                             ((r+native_radius)/(r-rc))^3
    base_depth = first(g.depths)
    isfinite(base_depth) && base_depth >= 0 || return Inf
    best = Inf
    for ((rc,J),depth,(mode,cardinal)) in zip(g.ellipses,g.depths,data.errors)
        isfinite(rc) && rc >= rr && isfinite(J) && J > 0 && isfinite(depth) && depth >= 0 || continue
        r = max(2rc,2base_radius,2native_radius)
        while r < best && r <= 64rr
            a, base = analytic(rc,J,depth,r),analytic(base_radius,base_jac,base_depth,r)
            margin = r-native_radius
            # Weight and distance changes multiply the existing absolute
            # nodal action. Only the change of Dᵀ numerator needs a bound
            # on the projected normal.
            distance = g.position_error/margin
            drift = 3distance*(1+distance)^2
            mass_error = g.weight_error+(1+g.weight_error)*drift
            unsigned = average_error*((r+native_radius)/margin)^3
            cardinal_node = mass_error+(1+g.weight_error)*unsigned
            # Replace the distance factor of the signed modal sum by
            # r^-3, and bound the remainder about that constant.
            signed = signed_error*(1+native_radius/r)^3+
                unsigned*(min(1.0,3native_radius/r)+g.weight_error)
            mode_node = g.node_deltas === nothing ? cardinal_node :
                        mass_error+min((1+g.weight_error)*unsigned,signed)
            lower = 1-cardinal*a-data.low_errors[2]*base-cardinal_node
            if lower > 0 && mode*a+data.low_errors[1]*base+mode_node <= 0.9tol*lower
                best = r
                break
            end
            r *= 1.25
        end
    end
    return nextfloat((best*(1+16eps(Float64)))^2)
end

"""
    _curved_gl_omission_region(panel, g=nothing; tol=1e-12)

Prepare a source-local exterior region for the native tensor GL rule.
The bound covers tensor Legendre modes through degree p ÷ 2 on each
axis, SL, and Dᵀ for any unit normal. It uses the absolute native
cardinal action as the denominator. Exact axis-aligned affine maps
have a built-in enclosure. Other charts can supply a
`_CurvedGLOmissionEnclosure` as `g` or by extending
`_curved_gl_omission_enclosure(panel)`. An unverified fit and an
unsupported rule both keep the pair.
Call _curved_gl_omits(region, x) with an absolute target position.
"""
function _curved_gl_omission_region(panel::CurvedPanel, g=nothing; tol::Real=1e-12)
    isfinite(tol) && 0 < tol < 1 || return nothing
    panel.kind === :gl || return nothing
    enclosure = g isa _CurvedGLOmissionEnclosure ? g : _curved_gl_omission_enclosure(panel)
    affine = panel.lmap isa _BilinearMap && panel.dmap === nothing
    affine || enclosure isa _CurvedGLOmissionEnclosure || return nothing
    data = _curved_omission_rule_data(panel)
    data === nothing && return nothing
    if enclosure isa _CurvedGLOmissionEnclosure
        radius2 = _curved_omission_enclosed_radius(panel,data,enclosure,Float64(tol))
        return isfinite(radius2) ? _CurvedGLOmissionRegion(enclosure.center,radius2) : nothing
    end
    geometry = _curved_omission_affine_geometry(panel,panel.lmap)
    geometry === nothing && return nothing
    radius2 = _curved_omission_affine_radius(data,geometry,Float64(tol))
    return isfinite(radius2) ? _CurvedGLOmissionRegion(geometry.center,radius2) : nothing
end
