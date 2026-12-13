"""
    _curved_gl_self_rows!(rows, stencils, workspace, Val(kernel))

Fill a p² × p² matrix of raw GL own-node rows. Source cardinal indices
run down the columns, and target nodes index the columns. Reuse one
workspace per concurrent batch.
"""
function _curved_gl_self_rows!(rows::AbstractMatrix{Float64}, stencils::_CurvedGLSelfStencils,
                               workspace::_CurvedGLSelfWorkspace, kernel::Val)
    return _curved_gl_self_rows!(rows, stencils, workspace, kernel, nothing)
end

function _curved_gl_self_rows!(rows::AbstractMatrix{Float64}, stencils::_CurvedGLSelfStencils,
                               workspace::_CurvedGLSelfWorkspace, kernel::Val, jacobians)
    Base.require_one_based_indexing(rows)
    n = length(stencils.normals)
    size(rows) == (n, n) || throw(DimensionMismatch("a curved GL self batch must be p² × p²"))
    for j in 1:n
        _curved_gl_self_row!(view(rows, :, j), stencils, workspace, j, kernel, jacobians)
    end
    return rows
end

struct _CurvedGLSelfBatchCache
    stencils::_CurvedGLSelfStencils
    work::_CurvedGLSelfWorkspace
    jacobians::Union{Nothing,NTuple{2,_CurvedGLSelfJacobianSlices}}
end

# A constant tangent matrix bounds the metric variation only on smooth
# charts. Use the full Duffy rule when the two tangent fields vary enough
# that the ellipse estimate based on this matrix is unreliable.
function _curved_gl_self_batch_variation(g)
    yu, yv = _curved_surrogate_tangents(g, (0.5,0.5))
    su, sv = _norm3(yu), _norm3(yv)
    area = _norm3(_cross3(yu,yv))
    area > 0 || return Inf
    u = (sum(_norm3,g.cu) - _norm3(g.cu[1,1]))/su
    v = (sum(_norm3,g.cv) - _norm3(g.cv[1,1]))/sv
    return max(u,v)*su*sv/area
end

# The smaller radial rule is calibrated on affine and spherical panels.
# An isotropic second fundamental form with constant curvature identifies
# the latter at five interior points without relying on a mesh label.
_curved_gl_self_batch_affine(g) = max(size(g.coeffs)...) <= 2 && all(iszero,g.cuv)

function _curved_gl_self_batch_regular(g)
    _curved_gl_self_batch_affine(g) && return true
    points = ((0.5,0.5), (0.25,0.25), (0.25,0.75), (0.75,0.25), (0.75,0.75))
    curvature = 0.0
    for (i, uv) in enumerate(points)
        d = _curved_surrogate_derivatives(g, uv)
        e, f, h = _dot3(d.yu,d.yu), _dot3(d.yu,d.yv), _dot3(d.yv,d.yv)
        normal = _cross3(d.yu,d.yv)
        area = _norm3(normal)
        width = sqrt(e*h)
        area > 0.65width || return false
        normal = normal ./ area
        ll, mm, nn = _dot3(normal,d.yuu), _dot3(normal,d.yuv), _dot3(normal,d.yvv)
        if i == 1
            curvature = ll/e
            isfinite(curvature) && !iszero(curvature) || return false
        end
        tol = 1e-9abs(curvature)
        abs(ll-curvature*e) <= tol*e && abs(mm-curvature*f) <= tol*width &&
            abs(nn-curvature*h) <= tol*h || return false
    end
    return true
end

_curved_gl_self_batch_adapt(p, g, variation) =
    8 <= p <= 16 && max(size(g.coeffs)...) <= 26 && variation <= 0.85 && _curved_gl_self_batch_regular(g)

function _curved_gl_self_batch_radial_order(panel, g)
    p = length(panel.ru.x)
    variation = _curved_gl_self_batch_variation(g)
    _curved_gl_self_batch_adapt(p,g,variation) || return p + _CURVED_GL_SELF_RADIAL_PADDING
    d = max(size(g.coeffs)...)-1
    degree_padding = max(4, cld(d-13,2)+3) + (variation > 0.2)
    variation_padding = variation > 0.6 ? 10 : variation > 0.4 ? 7 : 0
    return p + min(max(degree_padding, variation_padding), _CURVED_GL_SELF_RADIAL_PADDING)
end

function _curved_gl_self_batch_resolved(panel, g, stencils, work, full_order, angular)
    p, nr = length(stencils.radial.density_nodes), length(stencils.radial.nodes)
    # On affine charts the supported radial orders integrate the
    # polynomial density exactly. The reduced angular rule still needs
    # a check, especially near corners on reparametrized curved charts.
    refine_radial = nr < full_order && !_curved_gl_self_batch_affine(g)
    !refine_radial && angular === nothing && return true
    radial = refine_radial ? _curved_gl_self_radial(p,min(nr+4,full_order)) : stencils.radial
    probe = _curved_gl_self_stencils(panel,g,radial)
    probe_work = _CurvedGLSelfWorkspace(probe)
    row, ref = zeros(p^2), zeros(p^2)
    for i in 1:p, j in 1:p
        (i in (1,p) || j in (1,p)) || continue
        node = (i-1)*p+j
        for kernel in (Val(:sl),Val(:dt))
            _curved_gl_self_row!(row,stencils,work,node,kernel)
            _curved_gl_self_row!(ref,probe,probe_work,node,kernel)
            error = sum(k -> abs(row[k]-ref[k]),eachindex(row))
            error <= 5e-13sum(abs,ref) || return false
        end
    end
    return true
end

function _curved_gl_self_measure_coefficients(g)
    m, n = size(g.coeffs)
    nu, nv = 4m-3, 4n-3
    U = [cospi((i-0.5)*(k-1)/nu) for i in 1:nu, k in 1:m]
    V = [cospi((i-0.5)*(k-1)/nv) for i in 1:nv, k in 1:n]
    samples(A, k) = view(U,:,1:size(A,1)) * map(x -> x[k], A) * transpose(view(V,:,1:size(A,2)))
    yu = ntuple(k -> samples(g.cu,k), Val(3))
    yv = ntuple(k -> samples(g.cv,k), Val(3))
    C = Matrix{Float64}(undef, nu, nv)
    @inbounds for i in eachindex(C)
        a = yu[2][i]*yv[3][i] - yu[3][i]*yv[2][i]
        b = yu[3][i]*yv[1][i] - yu[1][i]*yv[3][i]
        c = yu[1][i]*yv[2][i] - yu[2][i]*yv[1][i]
        C[i] = a*a + b*b + c*c
    end
    # J² is a polynomial of degree at most four times the position
    # degree in either coordinate. The DCT grid resolves that degree.
    FFTW.r2r!(C, FFTW.REDFT10, (1,2))
    C .*= inv(nu*nv)
    C[1,:] .*= 0.5
    C[:,1] .*= 0.5
    scale = sum(abs,C)
    limit, discarded = 96eps(Float64)*scale, 0.0
    k1, k2 = nu, nv
    for k in nu:-1:2
        tail = sum(abs,view(C,k,:))
        discarded + tail > limit && break
        discarded += tail
        k1 = k-1
    end
    for k in nv:-1:2
        tail = sum(abs,view(C,1:k1,k))
        discarded + tail > limit && break
        discarded += tail
        k2 = k-1
    end
    return C[1:k1,1:k2], scale
end

function _curved_gl_self_measure_slices(A, scale, radial)
    nr = length(radial.nodes)
    p = length(radial.density_nodes)
    C = Matrix{Float64}(undef, size(A,2), 2p*nr)
    degree = zeros(Int, size(C,2))
    for side in 1:2, (i,c) in enumerate(radial.density_nodes), (q,r) in enumerate(radial.nodes)
        k = q + nr*((i-1)+p*(side-1))
        x = _surrogate_coordinate(muladd(r,side-1-c,c))
        @inbounds for j in axes(A,2)
            C[j,k] = _surrogate_cheb_column(A,x,j)
        end
        col = view(C,:,k)
        lower = 2col[1] - sum(abs,col)
        # Bound the real-axis value by the constant minus the remaining
        # coefficient mass. Near a degenerate tangent use the exact
        # vector cross product so a scalar truncation stays harmless.
        lower > 0.16scale || continue
        discarded = 0.0
        m = length(col)
        while m > 1
            discarded += abs(col[m])
            discarded > 8eps(Float64)*lower && break
            m -= 1
        end
        degree[k] = m
    end
    return _CurvedGLSelfJacobianSlices(C,degree)
end

"""
    _curved_gl_self_batch_cache(panel, g[, radial])

Cache radial and angular data and the Jacobian measure for a stream of
own-node rows. The radial table can be shared by panels that select the
same order. A boundary refinement check can replace the reduced radial
and angular rules. Use one cache per concurrent caller.
"""
function _curved_gl_self_batch_cache(panel::CurvedPanel, g::_CurvedSurrogate,
                                     radial::_CurvedGLSelfRadial =
                                         _curved_gl_self_radial(length(panel.ru.x),
                                                                _curved_gl_self_batch_radial_order(panel,g)))
    p = length(panel.ru.x)
    variation = _curved_gl_self_batch_variation(g)
    angular = _curved_gl_self_batch_adapt(p,g,variation) ? _CurvedGLSelfAngularEstimate() : nothing
    stencils = _curved_gl_self_stencils(panel,g,radial; angular_order=angular)
    work = _CurvedGLSelfWorkspace(stencils)
    full_order = p + _CURVED_GL_SELF_RADIAL_PADDING
    if !_curved_gl_self_batch_resolved(panel,g,stencils,work,full_order,angular)
        length(radial.nodes) < full_order && (radial = _curved_gl_self_radial(p,full_order))
        stencils = _curved_gl_self_stencils(panel,g,radial)
        work = _CurvedGLSelfWorkspace(stencils)
    end
    jacobians = if p >= 8 && max(size(g.coeffs)...) <= 20
        A, scale = _curved_gl_self_measure_coefficients(g)
        (_curved_gl_self_measure_slices(permutedims(A),scale,radial),
         _curved_gl_self_measure_slices(A,scale,radial))
    else
        nothing
    end
    return _CurvedGLSelfBatchCache(stencils,work,jacobians)
end

function _curved_gl_self_rows!(rows::AbstractMatrix{Float64}, cache::_CurvedGLSelfBatchCache, kernel::Val)
    return _curved_gl_self_rows!(rows,cache.stencils,cache.work,kernel,cache.jacobians)
end
