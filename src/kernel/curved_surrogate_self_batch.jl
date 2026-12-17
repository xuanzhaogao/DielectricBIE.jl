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
    n = length(stencils.normals)
    _curved_gl_self_check_rows(rows, n, n)
    nodes = Base.OneTo(n)
    _curved_gl_self_fixed_rows!(rows,stencils,workspace,kernel,jacobians,nodes)
    return _curved_near_check_rows(rows,stencils,nodes)
end

function _curved_gl_self_fixed_rows!(rows, stencils, workspace, kernel, jacobians, nodes)
    for (column, node) in enumerate(nodes)
        _curved_gl_self_integrate_row!(view(rows, :, column), stencils, workspace, Int(node), kernel, jacobians)
    end
    return rows
end

function _curved_gl_self_check_rows(rows, n, ntargets)
    Base.require_one_based_indexing(rows)
    size(rows) == (n, ntargets) ||
        throw(DimensionMismatch("a curved GL self batch must have p² entries per target column"))
    return nothing
end

struct _CurvedGLSelfRefinement
    stencils::_CurvedGLSelfStencils
    jacobians::Union{Nothing,NTuple{2,_CurvedGLSelfJacobianSlices}}
end

struct _CurvedGLSelfConvergence
    panel::CurvedPanel
    surrogate::_CurvedSurrogate
    measure::Union{Nothing,Tuple{Matrix{Float64},Float64}}
    refinements::Vector{_CurvedGLSelfRefinement}
    comparison::Vector{Float64}
    scratch::Union{Nothing,_CurvedGLSelfScratch}
    angular_rules::Dict{Int,Tuple{Vector{Float64},Vector{Float64}}}
    angular_refinements::Vector{Tuple{Matrix{_CurvedGLSelfTriangle},Int}}
    fallback::Ref{Union{Nothing,_CurvedGLSelfStencils}}
    local_frame::_CurvedGLSelfLocalCache
end

function _CurvedGLSelfConvergence(panel,g,measure,refinements,comparison,scratch,angular_rules,
                                  angular_refinements,fallback)
    frame = scratch === nothing ? _CurvedGLSelfLocalCache() : scratch.local_frame
    return _CurvedGLSelfConvergence(panel,g,measure,refinements,comparison,scratch,angular_rules,
                                    angular_refinements,fallback,frame)
end

struct _CurvedGLSelfBatchCache
    stencils::_CurvedGLSelfStencils
    work::_CurvedGLSelfWorkspace
    jacobians::Union{Nothing,NTuple{2,_CurvedGLSelfJacobianSlices}}
    convergence::Union{Nothing,_CurvedGLSelfConvergence}
    embedded::Union{Nothing,_CurvedGLSelfEmbeddedCache}
    interpolated::Union{Nothing,_CurvedGLSelfEmbeddedCache}
    reduced::Union{Nothing,_CurvedGLSelfEmbeddedCache}
end

_curved_near_source(cache::_CurvedGLSelfBatchCache) = _curved_near_source(cache.stencils)

const _CURVED_GL_SELF_REDUCED_RETRIES = Threads.Atomic{Int}(0)
const _CURVED_GL_SELF_INTERPOLATED_RETRIES = Threads.Atomic{Int}(0)
const _CURVED_GL_SELF_EMBEDDED_RETRIES = Threads.Atomic{Int}(0)
const _CURVED_GL_SELF_ORIGINAL_CHART = Threads.Atomic{Int}(0)
const _CURVED_GL_SELF_ORIGINAL_CHART_FAILURES = Threads.Atomic{Int}(0)

_curved_gl_self_original_chart_rows() =
    (rows=_CURVED_GL_SELF_ORIGINAL_CHART[], failures=_CURVED_GL_SELF_ORIGINAL_CHART_FAILURES[])

"""
    _curved_gl_self_rule_retries()

Count rejected reduced, interpolated and embedded GL self evaluations process-wide,
including prepared batches and streams. Repeated node IDs count once per
rejected evaluation of the output row.
"""
_curved_gl_self_rule_retries() = (reduced=_CURVED_GL_SELF_REDUCED_RETRIES[],
                                 interpolated=_CURVED_GL_SELF_INTERPOLATED_RETRIES[],
                                 embedded=_CURVED_GL_SELF_EMBEDDED_RETRIES[])

"""
    _curved_gl_self_rule_retries(scratch)

Count the rejected reduced, interpolated and embedded evaluations in streams that
use this scratch. The prepared batch-cache entry updates the process totals.
"""
_curved_gl_self_rule_retries(scratch::_CurvedGLSelfScratch) =
    (reduced=scratch.reduced_retries[],interpolated=scratch.interpolated_retries[], embedded=scratch.embedded_retries[])

function _curved_gl_self_rule_retry!(rejected,nodes,stream,process)
    any(rejected) || return false
    n = count(i -> rejected[i],nodes)
    stream === nothing || (stream[] += n)
    Threads.atomic_add!(process,n)
    return true
end

# A prepared fixed rule remains available for diagnostics.
_CurvedGLSelfBatchCache(stencils, work, jacobians) =
    _CurvedGLSelfBatchCache(stencils, work, jacobians, nothing)
_CurvedGLSelfBatchCache(stencils, work, jacobians, convergence) =
    _CurvedGLSelfBatchCache(stencils, work, jacobians, convergence, nothing)
_CurvedGLSelfBatchCache(stencils, work, jacobians, convergence, embedded) =
    _CurvedGLSelfBatchCache(stencils, work, jacobians, convergence, embedded, nothing, nothing)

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

# The chart's tangent-mode mass relative to its midpoint metric
# screens the smaller radial interpolant. Its angular rule still uses
# the metric at each target, and both action witnesses must pass.
_curved_gl_self_try_reduced(panel,g) =
    _curved_gl_self_try_interpolation(panel,g) && _curved_gl_self_batch_variation(g) <= 0.85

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

function _curved_gl_self_measure_coefficients(g,tensor=_CurvedGLSelfTensor())
    m, n = size(g.coeffs)
    nu, nv = 4m-3, 4n-3
    U = _curved_tensor_matrix!(tensor.measure_u,m,nu)
    V = _curved_tensor_matrix!(tensor.measure_v,n,nv)
    @inbounds for i in 1:nu, k in 1:m
        U[k,i] = cospi((i-0.5)*(k-1)/nu)
    end
    @inbounds for j in 1:nv, k in 1:n
        V[k,j] = cospi((j-0.5)*(k-1)/nv)
    end
    coeffs = _curved_tensor_coefficients!(tensor.coefficients,(g.cu,g.cv),m,n)
    mul!(_curved_tensor_matrix!(tensor.measure_slices,nv,6m),transpose(V),coeffs)
    values = _curved_tensor_matrix!(tensor.product,6nv,nu)
    mul!(values,_curved_tensor_matrix!(tensor.measure_slices,6nv,m),U)
    C = _curved_tensor_matrix!(tensor.basis,nu,nv)
    @inbounds for j in 1:nv, i in 1:nu
        yu = (values[j,i],values[j+nv,i],values[j+2nv,i])
        yv = (values[j+3nv,i],values[j+4nv,i],values[j+5nv,i])
        a,b,c = _cross3(yu,yv)
        C[i,j] = a*a + b*b + c*c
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

function _CurvedGLSelfJacobianSlices(m::Int, columns::Int)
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
        col = view(C,1:size(A,2),k)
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

function _curved_gl_self_jacobians(measure,radial,scratch=nothing;slot=0)
    coefficients, scale = measure
    return ntuple(Val(2)) do axis
        A = axis == 1 ? PermutedDimsArray(coefficients, (2,1)) : coefficients
        scratch === nothing && return _curved_gl_self_measure_slices(A, scale, radial)
        m, columns = size(A,2), 2length(radial.nodes)*length(radial.density_nodes)
        key = slot == 0 ? (axis,0,columns) : (axis,slot,0)
        slices = get(scratch.measure_slices,key,nothing)
        old_rows,old_columns = slices === nothing ? (0,0) : size(slices.coeffs)
        if old_rows < m || old_columns < columns
            rows = max(old_rows,4cld(m,4))
            count = max(old_columns,slot == 0 ? columns : 64cld(columns,64))
            slices = _CurvedGLSelfJacobianSlices(rows,count)
            scratch.measure_slices[key] = slices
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
    refined = _CurvedGLSelfStencils(radial, stencils.angular, slices, stencils.normals,
                                    stencils.max_angular, stencils.source)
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
        panel = state.panel
        angles = _curved_gl_self_angular_tables(panel.ru, panel.rv, state.surrogate,
                                                order, state.angular_rules, state.scratch, level)
        push!(state.angular_refinements, (angles, maximum(t -> length(t.weights), angles)))
    end
    return state.angular_refinements[level]
end

function _curved_gl_self_with_angular(s, (angles, n))
    return _CurvedGLSelfStencils(s.radial, angles, s.slices, s.normals, n, s.source)
end

function _curved_gl_self_excess(coarse, fine)
    difference, scale = 0.0, 0.0
    @inbounds @simd for j in eachindex(coarse, fine)
        difference += abs(coarse[j] - fine[j])
        scale += abs(fine[j])
    end
    return difference - _CURVED_GL_SELF_AGREEMENT * scale
end

# Dᵀ may vanish even on a non-affine chart. In that case a relative
# comparison sees only rounding in the normal projection. Use the SL
# action of the same rule divided by a length to scale that noise.
function _curved_gl_self_roundoff!(state, high, work, node, jacobians, ::Val{K}) where K
    K === :dt || return 0.0
    _curved_gl_self_integrate_row!(state.comparison, high, work, node, Val(:sl), jacobians)
    return 4eps(Float64) * sum(abs, state.comparison) / state.surrogate.diameter
end

# Agreement between rules on one surrogate cannot measure error in its
# projected second derivatives. This screen selects original-chart work
# for a weak nonzero, dimensionless Dᵀ action.
_curved_gl_self_weak(scale) = 0.0 < scale <= 1e-3

@noinline function _curved_gl_self_original_chart!(row, panel, node, exits)
    exact = try
        _curved_gl_exact_self_row!(similar(row),panel,node,Val(:dt),exits)
    catch err
        _surrogate_chart_error(err) || rethrow()
        Threads.atomic_add!(_CURVED_GL_SELF_ORIGINAL_CHART_FAILURES,1)
        return false
    end
    copyto!(row,exact)
    Threads.atomic_add!(_CURVED_GL_SELF_ORIGINAL_CHART,1)
    return true
end

function _curved_gl_self_composite_gauss(order)
    nodes, weights = gausslegendre(order)
    # Four equal pieces on [-1,1]. Each piece has its own Gauss rule.
    x = [muladd(0.25, t, (2piece-5)/4) for piece in 1:4 for t in nodes]
    return x, repeat(weights ./ 4, 4)
end

function _curved_gl_self_fallback!(row, state, base, work, node, kernel)
    stencils = state.fallback[]
    if stencils === nothing
        p = length(base.radial.density_nodes)
        radial_cap = length(base.radial.nodes) + _CURVED_GL_SELF_MAX_RADIAL_REFINEMENTS*_CURVED_GL_SELF_RADIAL_INCREMENT
        angular_cap = base.max_angular + _CURVED_GL_SELF_MAX_ANGULAR_REFINEMENTS*_CURVED_GL_SELF_ANGULAR_INCREMENT
        nr = max(48, p + _CURVED_GL_SELF_RADIAL_PADDING, cld(radial_cap, 4))
        x, w = _curved_gl_self_composite_gauss(nr)
        radial = _curved_gl_self_radial(p, (x .+ 1) ./ 2, w ./ 2)
        na = max(64, _CURVED_SELF_LANES * cld(angular_cap, 4*_CURVED_SELF_LANES))
        # Keep the physical sinh map and replace its one Gaussian rule
        # by a composite rule. Use a private dictionary since the key
        # counts points and may also name an ordinary Gaussian rule.
        rules = Dict(4na => _curved_gl_self_composite_gauss(na))
        panel = state.panel
        g = state.surrogate
        angular = _curved_gl_self_angular_tables(panel.ru, panel.rv, g, 4na, rules, nothing, 0)
        slices = _curved_gl_self_panel_slices(g, radial, nothing)
        stencils = _CurvedGLSelfStencils(radial, angular, slices, base.normals, 4na, base.source)
        state.fallback[] = stencils
    end
    length(work.kernel) < stencils.max_angular && resize!(work.kernel, stencils.max_angular)
    # Evaluate the vector Jacobian on the composite rule.
    return _curved_gl_self_integrate_row!(row, stencils, work, node, kernel)
end

"""
    _curved_gl_self_batch_cache(panel, g[, radial])

Cache radial and angular data and the Jacobian measure for a stream of
own-node rows. Use the supplied radial table as the starting order, with
a minimum of p+16 for the Gaussian fallback. Resolved fits can use shared
Gauss–Kronrod points first. Check each row against a lower order in each
direction with the other held fixed. At the Gaussian refinement limit use
composite quadrature.
Use one cache per concurrent caller.
"""
function _curved_gl_self_batch_cache(panel::CurvedPanel, g::_CurvedSurrogate,
                                     radial::_CurvedGLSelfRadial =
                                         _curved_gl_self_radial(length(panel.ru.x),
                                                                _curved_gl_self_batch_radial_order(panel,g)))
    return _curved_gl_self_batch_cache(panel, g, radial, nothing)
end

function _curved_gl_self_batch_cache(panel, g, radial, scratch; embedded=true)
    use_embedded = embedded && _curved_gl_self_uses_embedded(panel, g, radial)
    p = length(panel.ru.x)
    full_order = p + _CURVED_GL_SELF_RADIAL_PADDING
    length(radial.nodes) < full_order && (radial = _curved_gl_self_stream_radial(p,full_order,scratch))
    stencils = _curved_gl_self_stencils(panel,g,radial; scratch)
    work = _CurvedGLSelfWorkspace(stencils)
    measure = if p >= 8 && max(size(g.coeffs)...) <= 20
        tensor = scratch === nothing ? _CurvedGLSelfTensor() : scratch.tensor
        _curved_gl_self_measure_coefficients(g,tensor)
    end
    jacobians = _curved_gl_self_jacobians(measure, radial, scratch)
    refinements = use_embedded ? _CurvedGLSelfRefinement[] :
        [_curved_gl_self_refinement(stencils, g, measure, 1, scratch)]
    rules = scratch === nothing ? Dict{Int,Tuple{Vector{Float64},Vector{Float64}}}() : scratch.gauss
    fallback = Ref{Union{Nothing,_CurvedGLSelfStencils}}(nothing)
    convergence = _CurvedGLSelfConvergence(panel, g, measure, refinements, zeros(p^2), scratch,
                                           rules, [], fallback)
    # An owned batch can retain the embedded tables with its own scratch.
    if use_embedded
        embedded_scratch = scratch === nothing ? _CurvedGLSelfScratch() : scratch
        embedded_cache = _curved_gl_self_embedded_cache(panel,g,embedded_scratch,measure)
        interpolated_cache = _curved_gl_self_try_interpolation(panel,g) ?
            _curved_gl_self_embedded_cache(panel,g,embedded_scratch,measure;interpolate=true,angular_source=embedded_cache) : nothing
        reduced_cache = _curved_gl_self_try_reduced(panel,g) ?
            _curved_gl_self_embedded_cache(panel,g,embedded_scratch,measure;
                interpolate=true,angular_source=embedded_cache,reduced=true) : nothing
        return _CurvedGLSelfBatchCache(stencils,work,jacobians,convergence,
                                       embedded_cache,interpolated_cache,reduced_cache)
    end
    return _CurvedGLSelfBatchCache(stencils,work,jacobians,convergence)
end

function _curved_gl_self_rows!(rows::AbstractMatrix{Float64}, panel::CurvedPanel, g::_CurvedSurrogate,
                               radial::_CurvedGLSelfRadial, scratch::_CurvedGLSelfScratch, kernel::Val)
    nodes = Base.OneTo(length(panel.normals))
    return _curved_gl_self_rows!(rows, panel, g, radial, scratch, nodes, kernel)
end

"""
    _curved_gl_self_rows!(rows, panel, g, radial, scratch, nodes, Val(kernel))

Fill the columns of a one-based p² × length(nodes) destination with raw
own-node rows in the order supplied by `nodes`. Node indices use the
panel's u-major order and may be repeated. The caller leases `scratch`
exclusively for this call.
"""
function _curved_gl_self_rows!(rows::AbstractMatrix{Float64}, panel::CurvedPanel, g::_CurvedSurrogate,
                               radial::_CurvedGLSelfRadial, scratch::_CurvedGLSelfScratch,
                               nodes::AbstractVector{<:Integer}, kernel::Val{K}) where K
    n = length(panel.normals)
    _curved_gl_self_check_rows(rows, n, length(nodes))
    K in (:sl, :dt) || throw(ArgumentError("kernel must be :sl or :dt"))
    for node in nodes
        1 <= node <= n || throw(BoundsError(Base.OneTo(n), node))
    end
    isempty(nodes) && return rows
    plan = _curved_gl_self_stream_plan(panel,g,radial,scratch)
    return _curved_gl_self_stream_rows!(rows,plan,nodes,kernel)
end

mutable struct _CurvedGLSelfStreamPlan
    panel::CurvedPanel
    geometry::_CurvedSurrogate
    radial::_CurvedGLSelfRadial
    scratch::_CurvedGLSelfScratch
    measure::Union{Nothing,Tuple{Matrix{Float64},Float64}}
    first::_CurvedGLSelfEmbeddedCache
    interpolate::Bool
    reduced::Bool
    refresh::Bool
end

_curved_near_source(plan::_CurvedGLSelfStreamPlan) = _curved_near_source(plan.panel)

function _curved_gl_self_stream_plan(panel,g,radial,scratch)
    if !_curved_gl_self_uses_embedded(panel,g,radial)
        return _curved_gl_self_batch_cache(panel,g,radial,scratch;embedded=false)
    end
    measure = maximum(size(g.coeffs)) <= 20 ? _curved_gl_self_measure_coefficients(g,scratch.tensor) : nothing
    interpolate = _curved_gl_self_try_interpolation(panel,g)
    reduced = interpolate && _curved_gl_self_try_reduced(panel,g)
    first = _curved_gl_self_embedded_cache(panel,g,scratch,measure;interpolate,stream=true,reduced)
    return _CurvedGLSelfStreamPlan(panel,g,radial,scratch,measure,first,interpolate,reduced,false)
end

function _curved_gl_self_stream_rows!(rows,cache::_CurvedGLSelfBatchCache,nodes,kernel)
    _curved_gl_self_gauss_rows!(rows,cache,kernel,nothing,nodes)
    return _curved_near_check_rows(rows,cache,nodes)
end

function _curved_gl_self_stream_rows!(rows,plan::_CurvedGLSelfStreamPlan,nodes,kernel)
    _curved_gl_self_stream_leased_rows!(rows,plan,nodes,kernel)
    return _curved_near_check_rows(rows,plan,nodes)
end

function _curved_gl_self_stream_leased_rows!(rows,plan,nodes,kernel)
    (;panel,geometry,radial,scratch,measure) = plan
    if plan.refresh
        # A previous call used the same leased slices for a retry.
        # Rebuild the first pass before another subset uses this plan.
        plan.first = _curved_gl_self_embedded_cache(panel,geometry,scratch,measure;
            interpolate=plan.interpolate,reduced=plan.reduced,angular_source=plan.first)
        plan.refresh = false
    end
    first = plan.first
    rejected = nothing
    if plan.reduced
        rejected = _curved_gl_self_embedded_rows!(rows,first,kernel,nodes;preliminary=true)
        _curved_gl_self_rule_retry!(rejected,nodes,scratch.reduced_retries,
                                   _CURVED_GL_SELF_REDUCED_RETRIES) || return rows
        plan.refresh = true
        first = _curved_gl_self_embedded_cache(panel,geometry,scratch,measure;interpolate=true,
                                               angular_source=first)
    end
    rejected = _curved_gl_self_embedded_rows!(rows,first,kernel,nodes,rejected)
    if plan.interpolate
        _curved_gl_self_rule_retry!(rejected,nodes,scratch.interpolated_retries,
                                   _CURVED_GL_SELF_INTERPOLATED_RETRIES) || return rows
        plan.refresh = true
        fine = _curved_gl_self_embedded_cache(panel,geometry,scratch,measure;angular_source=plan.first)
        rejected = _curved_gl_self_embedded_rows!(rows,fine,kernel,nodes,rejected;local_attempted=true)
    end
    _curved_gl_self_rule_retry!(rejected,nodes,scratch.embedded_retries,
                               _CURVED_GL_SELF_EMBEDDED_RETRIES) || return rows
    cache = _curved_gl_self_batch_cache(panel,geometry,radial,scratch;embedded=false)
    return _curved_gl_self_gauss_rows!(rows,cache,kernel,rejected,nodes)
end

function _curved_gl_self_rows!(rows::AbstractMatrix{Float64}, cache::_CurvedGLSelfBatchCache,
                               kernel::Val)
    nodes = Base.OneTo(length(cache.stencils.normals))
    _curved_gl_self_cached_rows!(rows,cache,kernel,nodes)
    return _curved_near_check_rows(rows,cache,nodes)
end

function _curved_gl_self_cached_rows!(rows,cache,kernel,nodes)
    rejected = nothing
    if cache.reduced !== nothing
        rejected = _curved_gl_self_embedded_rows!(rows,cache.reduced,kernel,nodes;preliminary=true)
        _curved_gl_self_rule_retry!(rejected,nodes,nothing,_CURVED_GL_SELF_REDUCED_RETRIES) || return rows
    end
    if cache.interpolated !== nothing
        rejected = _curved_gl_self_embedded_rows!(rows,cache.interpolated,kernel,nodes,rejected)
        _curved_gl_self_rule_retry!(rejected,nodes,nothing,_CURVED_GL_SELF_INTERPOLATED_RETRIES) || return rows
    end
    if cache.embedded !== nothing
        rejected = _curved_gl_self_embedded_rows!(rows,cache.embedded,kernel,nodes,rejected;
                                                  local_attempted=cache.interpolated !== nothing)
        _curved_gl_self_rule_retry!(rejected,nodes,nothing,_CURVED_GL_SELF_EMBEDDED_RETRIES) || return rows
    end
    return _curved_gl_self_gauss_rows!(rows, cache, kernel, rejected)
end

function _curved_gl_self_gauss_rows!(rows, cache, kernel::Val{K}, rejected,
                                     nodes=Base.OneTo(length(cache.stencils.normals))) where K
    state = cache.convergence
    base, work = cache.stencils, cache.work
    _curved_gl_self_check_rows(rows, length(base.normals), length(nodes))
    state === nothing && return _curved_gl_self_fixed_rows!(rows, base, work, kernel, cache.jacobians, nodes)
    initial = _CurvedGLSelfRefinement(base, cache.jacobians)
    try_zero = K === :dt && _curved_gl_self_try_zero_first(state.surrogate)
    for (column, index) in enumerate(nodes)
        node = Int(index)
        rejected === nothing || rejected[node] || continue
        row = view(rows, :, column)
        # The screen only schedules zero witnesses. Try a relative row once
        # if the world rule later identifies a weak row.
        if try_zero &&
           _curved_gl_self_recover_weak!(row,state.panel,state.surrogate,node,state.local_frame,false,false,false)
            continue
        end
        radial, angular = 1, 1
        while true
            finer = _curved_gl_self_refinement!(state, base, radial)
            coarser = radial == 1 ? initial : state.refinements[radial-1]
            high_angles = _curved_gl_self_angular_level!(state, base, angular)
            length(work.kernel) < high_angles[2] && resize!(work.kernel, high_angles[2])
            high = _curved_gl_self_with_angular(finer.stencils, high_angles)
            low_radial = _curved_gl_self_with_angular(coarser.stencils, high_angles)
            _curved_gl_self_integrate_row!(row, high, work, node, kernel, finer.jacobians)
            if K === :dt && radial == 1 && angular == 1 && _curved_gl_self_weak(sum(abs,row))
                _curved_gl_self_recover_weak!(row,state.panel,state.surrogate,node,state.local_frame) && break
            end
            _curved_gl_self_integrate_row!(state.comparison, low_radial, work, node, kernel, coarser.jacobians)
            excess = _curved_gl_self_excess(state.comparison, row)
            floor = excess <= 0 ? nothing : _curved_gl_self_roundoff!(state, high, work, node, finer.jacobians, kernel)
            if !(excess <= something(floor, 0.0))
                if radial == _CURVED_GL_SELF_MAX_RADIAL_REFINEMENTS
                    _curved_gl_self_fallback!(row, state, base, work, node, kernel)
                    break
                end
                radial += 1
                continue
            end
            low_angles = _curved_gl_self_angular_level!(state, base, angular-1)
            low_angular = _curved_gl_self_with_angular(finer.stencils, low_angles)
            _curved_gl_self_integrate_row!(state.comparison, low_angular, work, node, kernel, finer.jacobians)
            excess = _curved_gl_self_excess(state.comparison, row)
            if excess > 0 && floor === nothing
                floor = _curved_gl_self_roundoff!(state, high, work, node, finer.jacobians, kernel)
            end
            if excess <= something(floor, 0.0)
                if K === :dt && state.local_frame.rules isa _CurvedGLSelfInputLimited
                    if _curved_gl_self_weak(sum(abs,row))
                        Threads.atomic_add!(_CURVED_GL_SELF_INPUT_LIMITED_ROWS,1)
                    end
                elseif K === :dt && floor !== nothing && !iszero(sum(abs,row))
                    if !_curved_gl_self_recover_weak!(row,state.panel,state.surrogate,node,state.local_frame,true)
                        _curved_gl_self_fallback!(row,state,base,work,node,kernel)
                    end
                end
                break
            end
            if angular == _CURVED_GL_SELF_MAX_ANGULAR_REFINEMENTS
                _curved_gl_self_fallback!(row, state, base, work, node, kernel)
                break
            end
            angular += 1
        end
    end
    return rows
end
