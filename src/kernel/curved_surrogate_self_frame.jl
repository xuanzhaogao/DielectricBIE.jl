# Weak Dᵀ rows need the small normal component fitted in its own scale.
# Use the exact chart normal at the centre as a frame axis. Positions and
# target normals are projected before rounding to Float64.

function _curved_gl_self_local_panel(panel; sample_type=_surrogate_sample_type(panel))
    sample_type === BigFloat || return nothing
    chart = panel.lmap
    tangents(u,v) = (_map_derivative(t -> chart(t,v),u),_map_derivative(t -> chart(u,t),v))
    center = (BigFloat(0.5),BigFloat(0.5))
    tangent_u,tangent_v = map(SVector,tangents(center...))
    tangent = normalize(tangent_u)
    normal = normalize(cross(tangent_u,tangent_v))
    axes = (tangent,cross(normal,tangent),normal)
    all(a -> all(isfinite,a),axes) || return nothing
    origin = chart(center...)
    project(x) = map(axis -> dot(axis,SVector(x)),axes)
    local_map(u,v) = project(chart(u,v) .- origin)
    function local_tangents(u,v)
        a,b = tangents(BigFloat(u),BigFloat(v))
        return project(a),project(b)
    end
    # Normals from the caller were computed in world coordinates. A
    # rotation of those rounded vectors retains their tangential error.
    return CurvedPanel((0.0,0.0,0.0),local_map,panel.ru,panel.rv;flip=panel.flip,dmap=local_tangents)
end

struct _CurvedGLSelfInputLimited <: _CurvedGLSelfFrameRules
    noise::NTuple{3,Vector{Float64}}
end

_CurvedGLSelfInputLimited(panel::CurvedPanel) = _CurvedGLSelfInputLimited(ntuple(_ -> zeros(length(panel.points)),3))

struct _CurvedGLSelfAbsoluteZero <: _CurvedGLSelfFrameRules end

const _CURVED_GL_SELF_ZERO_HEIGHT = 32eps(Float64)^2
# A double-layer row has dimensionless action. Keep this absolute budget
# below 1e-15 on the unit operator scale, including both fit witnesses.
const _CURVED_GL_SELF_ZERO_ACTION = 1e-15

_curved_gl_self_local_height(g) = sum(c -> abs(c[3]),g.coeffs)

function _curved_gl_self_zero_samples(panel,diameter)
    limit = _CURVED_GL_SELF_ZERO_HEIGHT*diameter
    # Check the lifted height off both Lobatto grids before accepting
    # the normal bound from their independently sampled fits.
    return all(abs(panel.lmap(BigFloat(u),BigFloat(v))[3]) <= limit
               for u in (0.071,0.397,0.913), v in (0.143,0.683,0.977))
end

function _curved_gl_self_zero_bound(local_panel,g)
    _curved_gl_self_local_height(g) <= _CURVED_GL_SELF_ZERO_HEIGHT*g.diameter || return Inf
    u,v = g.cu[1],g.cv[1]
    nu,nv = _norm3(u),_norm3(v)
    du = sum(_norm3,view(vec(g.cu),2:length(g.cu));init=0.0)
    dv = sum(_norm3,view(vec(g.cv),2:length(g.cv));init=0.0)
    # The affine least stretch is at least area/Frobenius norm. Subtract
    # the Lipschitz bound of the nonconstant Jacobian to bound each chord.
    stretch = _norm3(_cross3(u,v))/hypot(nu,nv)-hypot(du,dv)
    stretch > 0 || return Inf
    jacobian = (nu+du)*(nv+dv)
    tilt = maximum(n -> hypot(n[1],n[2]),local_panel.normals)
    curvature = maximum((g.cuu,g.cuv,g.cvv)) do coefficients
        sum(c -> abs(c[3])+tilt*_norm3(c),coefficients)
    end
    # The tangent term cancels against the lifted target normal. Taylor
    # bounds the numerator by curvature*|delta|². Integrating 1/|delta|
    # over the square costs at most 2π√2 and the GL Lebesgue factor is ≤ p
    # in each direction. Round up the resulting bound for the action.
    p = length(local_panel.ru.x)
    return p^2*jacobian*curvature/stretch^3
end

function _curved_gl_self_local_fit(panel,n,diameter)
    previous = Matrix{SVector{3,BigFloat}}(undef,0,0)
    samples = _surrogate_samples(panel,BigFloat,n,previous)
    all(c -> all(isfinite,c),samples) || return nothing
    coefficients = _surrogate_compensated_coefficients(samples)
    component_scale = ntuple(k -> maximum(c -> abs(c[k]),coefficients),3)
    # Scale each coordinate separately when truncating. A global tail
    # budget would discard the normal modes of near-planar panels.
    scale = map(x -> iszero(x) ? 1.0 : x,component_scale)
    mass = map(c -> maximum(abs.(c)./scale),coefficients)
    u = 1+_surrogate_degree(vec(sum(mass;dims=2)),n,8e-17)
    v = 1+_surrogate_degree(vec(sum(mass;dims=1)),n,8e-17)
    return _CurvedSurrogate(panel,diameter,coefficients[1:u,1:v])
end

struct _CurvedGLSelfLocalGauss
    high::_CurvedGLSelfStencils
    witnesses::NTuple{3,_CurvedGLSelfStencils}
    work::_CurvedGLSelfWorkspace
end

struct _CurvedGLSelfLocalWitness
    stencils::_CurvedGLSelfStencils
    work::_CurvedGLSelfWorkspace
    jacobians::Union{Nothing,NTuple{2,_CurvedGLSelfJacobianSlices}}
end

mutable struct _CurvedGLSelfLocalRules <: _CurvedGLSelfFrameRules
    panel::CurvedPanel
    fine::_CurvedSurrogate
    coarse_order::Int
    coarse::Union{Nothing,_CurvedSurrogate}
    embedded::Union{Nothing,_CurvedGLSelfEmbeddedCache}
    witness::Union{Nothing,_CurvedGLSelfLocalWitness}
    gaussian::Union{Nothing,_CurvedGLSelfLocalGauss}
    tried_coarse::Bool
    tried_gaussian::Bool
    row::Vector{Float64}
    comparison::Vector{Float64}
end

function _curved_gl_self_local_rules(panel,g,sample_type=_surrogate_sample_type(panel))
    sample_type === BigFloat || return _CurvedGLSelfInputLimited(panel)
    local_panel = try
        _curved_gl_self_local_panel(panel;sample_type)
    catch err
        _surrogate_chart_error(err) || rethrow()
        nothing
    end
    local_panel === nothing && return _CurvedGLSelfInputLimited(panel)
    coarse_order,fine_order = maximum(size(g.coeffs)) <= 10 ? (12,18) : (20,28)
    fine = _curved_gl_self_local_fit(local_panel,fine_order,g.diameter)
    fine === nothing && return nothing
    bound = _curved_gl_self_zero_bound(local_panel,fine)
    if bound <= _CURVED_GL_SELF_ZERO_ACTION/2
        rule = gl_tensor_rule(length(panel.ru.x))
        standard = _curved_gl_self_matches_rules(panel,(;density_nodes=rule.x)) &&
                   panel.ru.bw == panel.rv.bw == rule.bw
        coarse = standard ? _curved_gl_self_local_fit(local_panel,coarse_order,g.diameter) : nothing
        if coarse !== nothing && bound+_curved_gl_self_zero_bound(local_panel,coarse) <= _CURVED_GL_SELF_ZERO_ACTION &&
           _curved_gl_self_zero_samples(local_panel,g.diameter)
            return _CurvedGLSelfAbsoluteZero()
        end
    end
    embedded = _curved_gl_self_batch_variation(fine) <= 0.85 ?
        _curved_gl_self_embedded_cache(local_panel,fine,_CurvedGLSelfScratch();stream=true) : nothing
    return _CurvedGLSelfLocalRules(local_panel,fine,coarse_order,nothing,embedded,nothing,nothing,false,false,
                                  zeros(length(panel.points)),zeros(length(panel.points)))
end

function _curved_gl_self_local_prepare_coarse!(rules)
    rules.tried_coarse && return nothing
    rules.tried_coarse = true
    # Only prepare the independent Lobatto witness when the world fit
    # cannot witness this row. Its geometry has private slice storage.
    try
        rules.coarse = _curved_gl_self_local_fit(rules.panel,rules.coarse_order,rules.fine.diameter)
        high,coarse = rules.embedded,rules.coarse
        if high !== nothing && coarse !== nothing
            radial = high.stencils.radial
            slices = _curved_gl_self_panel_slices(coarse,radial,nothing)
            stencils = _CurvedGLSelfStencils(radial,high.stencils.angular,slices,high.stencils.normals,0)
            measure = maximum(size(coarse.coeffs)) <= 20 ? _curved_gl_self_measure_coefficients(coarse) : nothing
            jacobians = _curved_gl_self_jacobians(measure,radial)
            rules.witness = _CurvedGLSelfLocalWitness(stencils,_CurvedGLSelfWorkspace(stencils),jacobians)
        end
    catch err
        _surrogate_chart_error(err) || rethrow()
    end
    return nothing
end

function _curved_gl_self_local_gauss(rules)
    _curved_gl_self_local_prepare_coarse!(rules)
    panel,coarse_fit,fine_fit = rules.panel,rules.coarse,rules.fine
    coarse_fit === nothing && return nothing
    p = length(panel.ru.x)
    radial = _curved_gl_self_radial(p,p+_CURVED_GL_SELF_RADIAL_PADDING+4)
    lower_radial = _curved_gl_self_radial(p,p+_CURVED_GL_SELF_RADIAL_PADDING)
    high = _curved_gl_self_stencils(panel,fine_fit,radial;angular_order=_CurvedGLSelfAngularRefinement(24))
    lower_angles = _curved_gl_self_angular_tables(panel.ru,panel.rv,fine_fit,_CurvedGLSelfAngularRefinement(12),
        Dict{Int,Tuple{Vector{Float64},Vector{Float64}}}(),nothing,0)
    angular = _curved_gl_self_with_angular(high,(lower_angles,maximum(a -> length(a.weights),lower_angles)))
    radial_check = _CurvedGLSelfStencils(lower_radial,high.angular,
        _curved_gl_self_panel_slices(fine_fit,lower_radial,nothing),high.normals,high.max_angular)
    geometry = _CurvedGLSelfStencils(radial,high.angular,
        _curved_gl_self_panel_slices(coarse_fit,radial,nothing),high.normals,high.max_angular)
    largest = maximum(s -> s.rows,geometry.slices) > maximum(s -> s.rows,high.slices) ? geometry : high
    return _CurvedGLSelfLocalGauss(high,(radial_check,angular,geometry),_CurvedGLSelfWorkspace(largest))
end

const _CURVED_GL_SELF_LOCAL_ROWS = Threads.Atomic{Int}(0)
const _CURVED_GL_SELF_LOCAL_REJECTS = Threads.Atomic{Int}(0)
const _CURVED_GL_SELF_PLANAR_ROWS = Threads.Atomic{Int}(0)
const _CURVED_GL_SELF_ABSOLUTE_ZERO_ROWS = Threads.Atomic{Int}(0)
const _CURVED_GL_SELF_INPUT_LIMITED_ROWS = Threads.Atomic{Int}(0)

_curved_gl_self_local_frame_rows() =
    (rows=_CURVED_GL_SELF_LOCAL_ROWS[],rejected=_CURVED_GL_SELF_LOCAL_REJECTS[],planar=_CURVED_GL_SELF_PLANAR_ROWS[])

_curved_gl_self_weak_routes() = (absolute_zero=_CURVED_GL_SELF_ABSOLUTE_ZERO_ROWS[],
                                 input_limited=_CURVED_GL_SELF_INPUT_LIMITED_ROWS[])

function _curved_gl_self_local_embedded!(row,cache,node)
    jacobians = cache.jacobians === nothing ? (nothing,nothing) : cache.jacobians
    _curved_gl_self_embedded_node!(row,cache,node,Val(:dt),cache.interpolation,jacobians...)
    allowed = _CURVED_GL_SELF_AGREEMENT*sum(abs,row)
    return isfinite(allowed) && allowed > 0 &&
           sum(abs,cache.radial_error) <= allowed && sum(abs,cache.angular_error) <= allowed
end

function _curved_gl_self_local_row!(row,rules::_CurvedGLSelfLocalRules,node,world_checked)
    if rules.embedded !== nothing
        high = rules.embedded
        if _curved_gl_self_local_embedded!(rules.row,high,node)
            # With both orders already checked in each frame, the world
            # fit can witness the local fit. Weak normal rows where the
            # world fit loses precision use the independent local grid.
            if world_checked && _curved_gl_self_excess(row,rules.row) <= 0
                copyto!(row,rules.row)
                return true
            end
            _curved_gl_self_local_prepare_coarse!(rules)
            witness = rules.witness
            if witness !== nothing
                # The high rule has checked both quadrature axes. Fix
                # its angular column and radial nodes for the fit check.
                length(witness.work.kernel) < length(high.work.kernel) &&
                    resize!(witness.work.kernel,length(high.work.kernel))
                _curved_gl_self_row!(rules.comparison,witness.stencils,witness.work,node,Val(:dt),
                                     witness.jacobians;angular_column=1)
                if _curved_gl_self_excess(rules.comparison,rules.row) <= 0
                    copyto!(row,rules.row)
                    return true
                end
            end
        end
    end
    if !rules.tried_gaussian
        rules.tried_gaussian = true
        rules.gaussian = try
            _curved_gl_self_local_gauss(rules)
        catch err
            _surrogate_chart_error(err) || rethrow()
            nothing
        end
    end
    extended = rules.gaussian
    extended === nothing && return false
    _curved_gl_self_row!(rules.row,extended.high,extended.work,node,Val(:dt))
    scale = sum(abs,rules.row)
    isfinite(scale) && scale > 0 || return false
    for witness in extended.witnesses
        _curved_gl_self_row!(rules.comparison,witness,extended.work,node,Val(:dt))
        _curved_gl_self_excess(rules.comparison,rules.row) <= 0 || return false
    end
    copyto!(row,rules.row)
    return true
end

# This enclosure of the fitted second derivatives selects a starting
# rule. Even on shallow charts the local fit and both axes are checked
# for the actual node before accepting a row.
function _curved_gl_self_local_first(g)
    curvature = max(sum(_norm3,g.cuu),sum(_norm3,g.cuv),sum(_norm3,g.cvv))
    return curvature <= 0.02g.diameter
end

@noinline function _curved_gl_self_local_frame!(cache,panel,g)
    if cache.source !== g
        cache.source = g
        cache.planar = _curved_gl_chart_is_planar(panel.lmap,g)
        cache.rules = if cache.planar
            nothing
        else
            try
                _curved_gl_self_local_rules(panel,g)
            catch err
                _surrogate_chart_error(err) || rethrow()
                nothing
            end
        end
    end
    return nothing
end

@noinline function _curved_gl_self_recover_weak!(row,panel,g,node,cache,world_checked=false,
                                                original=true,retry_local=true)
    _curved_gl_self_local_frame!(cache,panel,g)
    if cache.planar
        fill!(row,0.0)
        Threads.atomic_add!(_CURVED_GL_SELF_PLANAR_ROWS,1)
        return true
    end
    rules = cache.rules
    if rules isa _CurvedGLSelfAbsoluteZero
        fill!(row,0.0)
        Threads.atomic_add!(_CURVED_GL_SELF_ABSOLUTE_ZERO_ROWS,1)
        return true
    end
    if rules isa _CurvedGLSelfInputLimited
        world_checked && Threads.atomic_add!(_CURVED_GL_SELF_INPUT_LIMITED_ROWS,1)
        return world_checked
    end
    if retry_local && rules !== nothing && _curved_gl_self_local_row!(row,rules,node,world_checked)
        Threads.atomic_add!(_CURVED_GL_SELF_LOCAL_ROWS,1)
        return true
    end
    retry_local && Threads.atomic_add!(_CURVED_GL_SELF_LOCAL_REJECTS,1)
    return original && _curved_gl_self_original_chart!(row,panel,node)
end
