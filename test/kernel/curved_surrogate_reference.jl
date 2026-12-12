# Analytic chart displacements and normal numerators used by the review
# fixtures. The reference uses composite Gauss rules in the untransformed
# triangle coordinates and evaluates the original chart.
using LinearAlgebra: cross, dot, norm
using FastGaussQuadrature: gausslegendre

function _review_map(::Val{:skew}, u, v)
    return (u + 0.9v, 0.5v, 0.3sin(1.3u + 0.7v) + 0.2u*v^2)
end
_review_map(::Val{:sphere}, u, v) = _review_sphere(u, v)
_review_map(::Val{:small_sphere}, u, v) = _review_sphere(u/8, v/8)
_review_sphere(u, v) = let x = (u - 1, v - 1, one(u)); x ./ norm(x) end
_review_map(::Val{:torus}, u, v) = let (sφ, cφ) = sincos(0.3 + 0.1u), (sθ, cθ) = sincos(0.2 + 0.1v)
    ((2 + cθ)*cφ, (2 + cθ)*sφ, sθ)
end
_review_map(::Val{:cylinder2}, u, v) = (2u, sin(v), cos(v))
_review_map(::Val{:cylinder4}, u, v) = (4u, sin(v), cos(v))

function _review_panel(DB, kind, p; flip = false, float_only = false)
    origin = _review_map(kind, 0.0, 0.0)
    local_map(u, v) = _review_map(kind, u, v) .- _review_map(kind, zero(u), zero(v))
    float_map(u::Float64, v::Float64) = local_map(u, v)
    derivative = DB._map_derivative
    dmap(u, v) = (derivative(t -> _review_map(kind, t, v), u),
                  derivative(t -> _review_map(kind, u, t), v))
    rule = DB.gl_tensor_rule(p)
    return DB.CurvedPanel(origin, float_only ? float_map : local_map, rule, rule; flip, dmap)
end

@inline _review_cosm1(t) = -2sin(t/2)^2

# The alternating series is well conditioned here, where |t| <= 2.
function _review_sinmt(t)
    term = -t^3/6
    s = term
    for n in 2:13
        term *= -t^2/((2n)*(2n+1))
        s += term
    end
    return s
end

function _review_displacement(::Val{:skew}, (u,v), (du,dv), n)
    t, h = 1.3u + 0.7v, 1.3du + 0.7dv
    rem = 0.3*(sin(t)*_review_cosm1(h) + cos(t)*_review_sinmt(h)) +
          0.2*(u*dv^2 + du*dv*(2v + dv))
    z = 0.3cos(t)*h + 0.2*(du*v^2 + 2u*v*dv) + rem
    return (du + 0.9dv, 0.5dv, z), -n[3]*rem
end

for (kind, s) in ((:sphere, 1), (:small_sphere, 8))
    @eval function _review_displacement(::Val{$(QuoteNode(kind))}, (u,v), (du,dv), n)
        a = (u/$s - 1, v/$s - 1, 1.0)
        h = (du/$s, dv/$s, 0.0)
        r, t = norm(a), norm(a .+ h)
        dr = (2dot(a,h) + dot(h,h))/(r + t)
        d = (h .- (dr/r).*a) ./ t
        return d, copysign(dot(d,d)/2, dot(n,a))
    end
end

for (kind, width) in ((:cylinder2, 2), (:cylinder4, 4))
    @eval function _review_displacement(::Val{$(QuoteNode(kind))}, (_,v), (du,dv), n)
        r = 2sin(dv/2)
        d = ($width*du, r*cos(v + dv/2), -r*sin(v + dv/2))
        return d, copysign(r*r/2, n[2]*sin(v) + n[3]*cos(v))
    end
end

function _review_displacement(::Val{:torus}, (u,v), (du,dv), n)
    φ, θ = 0.3 + 0.1u, 0.2 + 0.1v
    h, k = 0.1du, 0.1dv
    R = 2 + cos(θ + k)
    radial = -2sin(θ + k/2)*sin(k/2) + R*_review_cosm1(h)
    tangential = R*sin(h)
    d = (radial*cos(φ) - tangential*sin(φ), radial*sin(φ) + tangential*cos(φ), 2cos(θ + k/2)*sin(k/2))
    sign = copysign(1.0, dot(n, (cos(θ)*cos(φ), cos(θ)*sin(φ), sin(θ))))
    return d, -sign*(_review_cosm1(k) + R*cos(θ)*_review_cosm1(h))
end

function _review_cardinal!(out, x, bw, t)
    j = findfirst(==(t), x)
    if j !== nothing
        fill!(out, 0.0)
        out[j] = 1.0
    else
        s = 0.0
        for i in eachindex(x)
            out[i] = bw[i]/(t - x[i])
            s += out[i]
        end
        out ./= s
    end
    return nothing
end

function _review_cuts(center, scale)
    cuts = [0.0, center, 1.0]
    h = scale/2
    while h < 1
        center - h > 0 && push!(cuts, center - h)
        center + h < 1 && push!(cuts, center + h)
        h *= 2
    end
    return sort!(unique!(cuts))
end

@inline _review_cross(a,b) = (a[2]*b[3] - a[3]*b[2],
                            a[3]*b[1] - a[1]*b[3],
                            a[1]*b[2] - a[2]*b[1])

function _review_reference(kind, P, j, order)
    x = P.ru.x
    p = length(x)
    c = (x[cld(j,p)], x[mod1(j,p)])
    n = P.normals[j]
    yu, yv = P.dmap(c...)
    corners = ((0.0,0.0), (1.0,0.0), (1.0,1.0), (0.0,1.0))
    z, w = gausslegendre(order)
    t, w = (z .+ 1) ./ 2, w ./ 2
    s, d = zeros(p^2), zeros(p^2)
    L, M = zeros(p), zeros(p)
    bw = [inv(prod(x[i]-x[k] for k in eachindex(x) if i != k)) for i in eachindex(x)]
    for k in 1:4
        a, b = corners[k] .- c, corners[mod1(k+1,4)] .- c
        edge = b .- a
        A, E = a[1].*yu .+ a[2].*yv, edge[1].*yu .+ edge[2].*yv
        center = clamp(-dot(A,E)/dot(E,E), 0.0, 1.0)
        cuts = _review_cuts(center, norm(A .+ center.*E)/norm(E))
        area = abs(a[1]*b[2] - a[2]*b[1])
        for l in 1:length(cuts)-1, i in eachindex(t)
            span = cuts[l+1] - cuts[l]
            ray = a .+ (cuts[l] + span*t[i]).*edge
            for q in eachindex(t)
                r = t[q]
                Δ = r.*ray
                uv = c .+ Δ
                disp, nd = _review_displacement(kind, c, Δ, n)
                tu, tv = P.dmap(uv...)
                r2 = dot(disp,disp)
                sl = r*area*span*w[i]*w[q]*norm(_review_cross(tu,tv))/(4π*sqrt(r2))
                dt = sl*nd/r2
                _review_cardinal!(L, x, bw, uv[1])
                _review_cardinal!(M, x, bw, uv[2])
                for iu in 1:p
                    @inbounds @simd for iv in 1:p
                        krow = (iu-1)*p + iv
                        aij = L[iu]*M[iv]
                        s[krow] += aij*sl
                        d[krow] += aij*dt
                    end
                end
            end
        end
    end
    return s, d
end
