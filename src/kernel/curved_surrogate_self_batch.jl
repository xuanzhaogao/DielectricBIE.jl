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
    _curved_gl_self_check_rows(rows, stencils)
    for j in axes(rows, 2)
        _curved_gl_self_row!(view(rows, :, j), stencils, workspace, j, kernel, jacobians)
    end
    return rows
end

function _curved_gl_self_check_rows(rows, stencils)
    Base.require_one_based_indexing(rows)
    n = length(stencils.normals)
    size(rows) == (n, n) || throw(DimensionMismatch("a curved GL self batch must be p² × p²"))
    return nothing
end

struct _CurvedGLSelfRefinement
    stencils::_CurvedGLSelfStencils
    jacobians::Union{Nothing,NTuple{2,_CurvedGLSelfJacobianSlices}}
end

struct _CurvedGLSelfConvergence
    surrogate::_CurvedSurrogate
    measure::Union{Nothing,Tuple{Matrix{Float64},Float64}}
    refinements::Vector{_CurvedGLSelfRefinement}
    comparison::Vector{Float64}
    scratch::Union{Nothing,_CurvedGLSelfScratch}
    density_rules::NTuple{2,TensorRule1D}
    angular_rules::Dict{Int,Tuple{Vector{Float64},Vector{Float64}}}
    angular_refinements::Vector{Tuple{Matrix{_CurvedGLSelfTriangle},Int}}
end

struct _CurvedGLSelfBatchCache
    stencils::_CurvedGLSelfStencils
    work::_CurvedGLSelfWorkspace
    jacobians::Union{Nothing,NTuple{2,_CurvedGLSelfJacobianSlices}}
    convergence::Union{Nothing,_CurvedGLSelfConvergence}
end

# A prepared fixed rule remains available for diagnostics.
_CurvedGLSelfBatchCache(stencils, work, jacobians) =
    _CurvedGLSelfBatchCache(stencils, work, jacobians, nothing)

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

_curved_gl_self_batch_radial_order(panel, g) = length(panel.ru.x) + _CURVED_GL_SELF_RADIAL_PADDING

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

function _CurvedGLSelfJacobianSlices(m, columns)
    return _CurvedGLSelfJacobianSlices(Matrix{Float64}(undef, m, columns), zeros(Int, columns))
end

function _curved_gl_self_measure_slices(A, scale, radial,
                                       slices=_CurvedGLSelfJacobianSlices(size(A,2), 2length(radial.nodes)*length(radial.density_nodes)))
    nr = length(radial.nodes)
    p = length(radial.density_nodes)
    C, degree = slices.coeffs, slices.degree
    fill!(degree, 0)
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
    return slices
end

_curved_gl_self_jacobians(::Nothing, radial, scratch=nothing) = nothing

function _curved_gl_self_jacobians(measure, radial, scratch=nothing)
    coefficients, scale = measure
    return ntuple(Val(2)) do axis
        A = axis == 1 ? PermutedDimsArray(coefficients, (2,1)) : coefficients
        scratch === nothing && return _curved_gl_self_measure_slices(A, scale, radial)
        m, columns = size(A,2), 2length(radial.nodes)*length(radial.density_nodes)
        slices = get!(scratch.measure_slices, (axis, m, columns)) do
            _CurvedGLSelfJacobianSlices(m, columns)
        end
        return _curved_gl_self_measure_slices(A, scale, radial, slices)
    end
end

const _CURVED_GL_SELF_RADIAL_INCREMENT = 8
const _CURVED_GL_SELF_ANGULAR_INCREMENT = 8
# Reserve half of the action tolerance for geometry and roundoff. Apply
# this budget independently in each quadrature direction.
const _CURVED_GL_SELF_AGREEMENT = 2.5e-13
const _CURVED_GL_SELF_MAX_RADIAL_REFINEMENTS = 12
const _CURVED_GL_SELF_MAX_ANGULAR_REFINEMENTS = 12

_curved_gl_self_stream_radial(p, nr, ::Nothing) = _curved_gl_self_radial(p, nr)
function _curved_gl_self_stream_radial(p, nr, scratch::_CurvedGLSelfScratch)
    return get!(scratch.radial, (p,nr)) do
        _curved_gl_self_radial(p,nr)
    end
end

function _curved_gl_self_refinement(stencils, g, measure, level, scratch=nothing)
    nodes = stencils.radial.density_nodes
    nr = length(stencils.radial.nodes) + level * _CURVED_GL_SELF_RADIAL_INCREMENT
    radial = _curved_gl_self_stream_radial(length(nodes), nr, scratch)
    # The physical angular transform is independent of the radial order.
    slices = _curved_gl_self_panel_slices(g, radial, scratch)
    refined = _CurvedGLSelfStencils(radial, stencils.angular, slices, stencils.normals, stencils.max_angular)
    return _CurvedGLSelfRefinement(refined, _curved_gl_self_jacobians(measure, radial, scratch))
end

function _curved_gl_self_refinement!(state, stencils, level)
    if level > length(state.refinements)
        push!(state.refinements, _curved_gl_self_refinement(stencils, state.surrogate, state.measure, level, state.scratch))
    end
    return state.refinements[level]
end

function _curved_gl_self_angular_level!(state, stencils, level)
    level == 0 && return stencils.angular, stencils.max_angular
    if level > length(state.angular_refinements)
        order = _CurvedGLSelfAngularRefinement(level*_CURVED_GL_SELF_ANGULAR_INCREMENT)
        ru, rv = state.density_rules
        angles = _curved_gl_self_angular_tables(ru, rv, state.surrogate, order, state.angular_rules, state.scratch, level)
        push!(state.angular_refinements, (angles, maximum(t -> length(t.weights), angles)))
    end
    return state.angular_refinements[level]
end

function _curved_gl_self_with_angular(s, (angles, n))
    return _CurvedGLSelfStencils(s.radial, angles, s.slices, s.normals, n)
end

function _curved_gl_self_agrees(coarse, fine)
    difference, scale = 0.0, 0.0
    @inbounds @simd for j in eachindex(coarse, fine)
        difference += abs(coarse[j] - fine[j])
        scale += abs(fine[j])
    end
    return isfinite(scale) && difference <= _CURVED_GL_SELF_AGREEMENT * scale
end

"""
    _curved_gl_self_batch_cache(panel, g[, radial])

Cache radial and angular data and the Jacobian measure for a stream of
own-node rows. Use the supplied radial table as the starting order, with
a minimum of p+16. Check each row against a lower order in each direction
with the other held fixed. Report an unresolved row at the refinement limit.
Use one cache per concurrent caller.
"""
function _curved_gl_self_batch_cache(panel::CurvedPanel, g::_CurvedSurrogate,
                                     radial::_CurvedGLSelfRadial =
                                         _curved_gl_self_radial(length(panel.ru.x),
                                                                _curved_gl_self_batch_radial_order(panel,g)))
    return _curved_gl_self_batch_cache(panel, g, radial, nothing)
end

function _curved_gl_self_batch_cache(panel, g, radial, scratch)
    p = length(panel.ru.x)
    full_order = p + _CURVED_GL_SELF_RADIAL_PADDING
    length(radial.nodes) < full_order && (radial = _curved_gl_self_stream_radial(p,full_order,scratch))
    stencils = _curved_gl_self_stencils(panel,g,radial; scratch)
    work = _CurvedGLSelfWorkspace(stencils)
    measure = p >= 8 && max(size(g.coeffs)...) <= 20 ? _curved_gl_self_measure_coefficients(g) : nothing
    jacobians = _curved_gl_self_jacobians(measure, radial, scratch)
    refined = _curved_gl_self_refinement(stencils, g, measure, 1, scratch)
    rules = scratch === nothing ? Dict{Int,Tuple{Vector{Float64},Vector{Float64}}}() : scratch.gauss
    convergence = _CurvedGLSelfConvergence(g, measure, [refined], zeros(p^2), scratch,
                                           (panel.ru,panel.rv), rules, [])
    return _CurvedGLSelfBatchCache(stencils, work, jacobians, convergence)
end

# Integrate one source using a stream's private scratch. All references
# to its temporary tables end before the stream starts another source.
function _curved_gl_self_rows!(rows::AbstractMatrix{Float64}, panel::CurvedPanel, g::_CurvedSurrogate,
                               radial::_CurvedGLSelfRadial, scratch::_CurvedGLSelfScratch, kernel::Val)
    cache = _curved_gl_self_batch_cache(panel, g, radial, scratch)
    return _curved_gl_self_rows!(rows, cache, kernel)
end

function _curved_gl_self_rows!(rows::AbstractMatrix{Float64}, cache::_CurvedGLSelfBatchCache,
                               kernel::Val{K}) where K
    state = cache.convergence
    base, work = cache.stencils, cache.work
    state === nothing && return _curved_gl_self_rows!(rows, base, work, kernel, cache.jacobians)
    _curved_gl_self_check_rows(rows, base)
    initial = _CurvedGLSelfRefinement(base, cache.jacobians)
    for node in axes(rows, 2)
        row = view(rows, :, node)
        radial, angular = 1, 1
        while true
            finer = _curved_gl_self_refinement!(state, base, radial)
            coarser = radial == 1 ? initial : state.refinements[radial-1]
            high_angles = _curved_gl_self_angular_level!(state, base, angular)
            length(work.kernel) < high_angles[2] && resize!(work.kernel, high_angles[2])
            high = _curved_gl_self_with_angular(finer.stencils, high_angles)
            low_radial = _curved_gl_self_with_angular(coarser.stencils, high_angles)
            _curved_gl_self_row!(row, high, work, node, kernel, finer.jacobians)
            _curved_gl_self_row!(state.comparison, low_radial, work, node, kernel, coarser.jacobians)
            if !_curved_gl_self_agrees(state.comparison, row)
                if radial == _CURVED_GL_SELF_MAX_RADIAL_REFINEMENTS
                    order = length(high.radial.nodes)
                    error("curved GL self $K row $node did not converge through radial order $order")
                end
                radial += 1
                continue
            end
            low_angles = _curved_gl_self_angular_level!(state, base, angular-1)
            low_angular = _curved_gl_self_with_angular(finer.stencils, low_angles)
            _curved_gl_self_row!(state.comparison, low_angular, work, node, kernel, finer.jacobians)
            _curved_gl_self_agrees(state.comparison, row) && break
            angular == _CURVED_GL_SELF_MAX_ANGULAR_REFINEMENTS &&
                error("curved GL self $K row $node did not converge through angular refinement $angular")
            angular += 1
        end
    end
    return rows
end
