# Geometric RAS and a panel-constant coarse space in the W^(1/2)-scaled variables.

function _gcq_core_bounds(points, indices)
    lo = ntuple(k -> minimum(i -> points[k, i], indices), 3)
    hi = ntuple(k -> maximum(i -> points[k, i], indices), 3)
    return lo, hi
end

function _gcq_cluster_cores(points, core_size)
    indices = collect(axes(points, 2))
    cores = Vector{Int}[]
    function split_leaf!(leaf)
        if length(leaf) <= core_size
            push!(cores, sort!(collect(leaf)))
        else
            lo, hi = _gcq_core_bounds(points, leaf)
            axis = argmax(hi .- lo)
            mid = length(leaf) ÷ 2
            # Every member of a child must lie on its side of the spatial split.
            sort!(leaf; by = i -> (points[axis, i], i))
            split_leaf!(view(leaf, 1:mid))
            split_leaf!(view(leaf, mid+1:length(leaf)))
        end
    end
    split_leaf!(indices)
    return cores
end

function _gcq_overlapping_domains(points, cores, overlap, halo_cap)
    iszero(halo_cap) && return cores
    tree = KDTree(points)
    domains = similar(cores)
    _tforeach_checked(eachindex(cores)) do b
        core = cores[b]
        lower, upper = _gcq_core_bounds(points, core)
        lo, hi = lower .- overlap, upper .+ overlap
        center = (lo .+ hi) ./ 2
        radius = norm(hi .- center)
        candidates = inrange(tree, collect(center), nextfloat(radius))
        # Include the core explicitly even if a bounding-sphere test rounds a boundary point away.
        halo = [i for i in candidates if !insorted(i, core) && all(k -> lo[k] <= points[k, i] <= hi[k], 1:3)]
        if length(halo) > halo_cap
            core_tree = KDTree(points[:, core])
            nearest = [(last(nn(core_tree, view(points, :, j))), j) for j in halo]
            halo = last.(partialsort!(nearest, 1:halo_cap))
        end
        domains[b] = sort!([core; halo])
    end
    return domains
end

function _gcq_restricted_matrix(A, nodes, owners)
    far, corr = A.far, A.corrections
    points = [ntuple(k -> far.sources[k, j], 3) for j in nodes]
    matrix = zeros(length(nodes), length(nodes))
    # BlockCorrection contains only the correction. Add back the same point kernel as the far field.
    _sub_node_rule!(matrix, points, view(far.weights, nodes), nodes, far.sources, far.norms,
                    :dt, node_rule_policy(far))
    matrix .*= -1
    first_col = 1
    while first_col <= length(nodes)
        block = owners[nodes[first_col]]
        if block == 0
            first_col += 1
            continue
        end
        source_range = corr.cols[block]
        near_rows, entries = corr.rows[block], corr.blocks[block]
        last_col = searchsortedlast(nodes, last(source_range))
        for (r, i) in enumerate(nodes)
            local_row = searchsortedfirst(near_rows, i)
            local_row <= length(near_rows) && near_rows[local_row] == i || continue
            @inbounds for k in first_col:last_col
                matrix[r, k] += entries[local_row, nodes[k] - first(source_range) + 1]
            end
        end
        first_col = last_col + 1
    end
    @inbounds for i in eachindex(nodes)
        matrix[i, i] += A.diag[nodes[i]]
    end
    return matrix
end

struct _GCQDomainFactor{F}
    core::Vector{Int}
    nodes::Vector{Int}
    keep::Vector{Int}
    factor::F
end

struct _GCQRAS{B}
    blocks::Vector{B}
    buffers::Vector{Matrix{Float64}}
end

function _gcq_ras(A, d, core_size, overlap, halo_cap)
    points = A.far.sources
    cores = _gcq_cluster_cores(points, core_size)
    domains = _gcq_overlapping_domains(points, cores, overlap, halo_cap)
    owners = zeros(Int, A.n)
    for (b, cols) in enumerate(A.corrections.cols)
        owners[cols] .= b
    end
    blocks = Vector{_GCQDomainFactor{LU{Float64, Matrix{Float64}, Vector{LinearAlgebra.BlasInt}}}}(undef, length(cores))
    _blas_single() do
        _tforeach_checked(sortperm(length.(domains); rev = true)) do i
            core, nodes = cores[i], domains[i]
            matrix = _gcq_restricted_matrix(A, nodes, owners)
            ds = d[nodes]
            matrix .*= ds ./ ds'
            blocks[i] = _GCQDomainFactor(core, nodes, searchsortedfirst.(Ref(nodes), core), lu!(matrix))
        end
    end
    return _GCQRAS(blocks, [zeros(length(s), 0) for s in domains])
end

function LinearAlgebra.mul!(y::AbstractMatrix, M::_GCQRAS, x::AbstractMatrix)
    _blas_single() do
        _tforeach_checked(eachindex(M.blocks)) do i
            block = M.blocks[i]
            work = M.buffers[i]
            if size(work, 2) != size(x, 2)
                work = Matrix{Float64}(undef, length(block.nodes), size(x, 2))
                M.buffers[i] = work
            end
            @inbounds for k in axes(x, 2), (j, node) in enumerate(block.nodes)
                work[j, k] = x[node, k]
            end
            ldiv!(block.factor, work)
            @inbounds for k in axes(y, 2), (j, node) in enumerate(block.core)
                y[node, k] = work[block.keep[j], k]
            end
        end
    end
    return y
end

function _gcq_panel_coarse_matrix(A, ranges, d, charge_rows)
    far, corr = A.far, A.corrections
    weights = abs.(far.weights)
    areas = [sum(view(weights, r)) for r in ranges]
    roots = sqrt.(areas)
    owners = zeros(Int, A.n)
    centers = zeros(3, length(ranges))
    normals = similar(centers)
    for (p, r) in enumerate(ranges)
        owners[r] .= p
        centers[:, p] .= (view(far.sources, :, r) * view(weights, r)) ./ areas[p]
        normals[:, p] .= view(far.norms, :, first(r))
    end
    # Empty source panels do not occupy a BlockCorrection index.
    correction_for_panel = zeros(Int, length(ranges))
    if corr !== nothing
        for (b, cols) in enumerate(corr.cols)
            p = owners[first(cols)]
            cols == ranges[p] || throw(ArgumentError("near correction block $b must span one complete source panel"))
            correction_for_panel[p] = b
        end
    end
    policy = node_rule_policy(far)
    points = [ntuple(k -> centers[k, p], 3) for p in eachindex(ranges)]
    signed_areas = [sum(view(far.weights, r)) for r in ranges]
    coarse = zeros(length(ranges), length(ranges))
    _tforeach_checked(eachindex(ranges)) do p
        rs = ranges[p]
        col = view(coarse, :, p)
        _sub_node_rule!(reshape(col, :, 1), view(points, p:p), view(signed_areas, p:p), eachindex(ranges),
                        centers, normals, :dt, policy)
        col .*= -1
        b = correction_for_panel[p]
        if b != 0
            rows = corr.rows[b]
            nodes = [ntuple(k -> far.sources[k, j], 3) for j in rs]
            near = copy(corr.blocks[b])
            near .*= -1
            _sub_node_rule!(near, nodes, view(far.weights, rs), rows, far.sources, far.norms, :dt, policy)
            # Replace the centroid rule on the near target fraction by the resolved nodal quadrature.
            sums = vec(sum(near; dims = 2))
            centroid_values = col[owners[rows]]
            for (k, i) in enumerate(rows)
                a = owners[i]
                col[a] -= weights[i] * (sums[k] + centroid_values[k]) / areas[a]
            end
        end
        col .*= roots ./ roots[p]
        coarse[p, p] += dot(view(weights, rs), view(A.diag, rs)) / areas[p]
    end
    basis = d ./ roots[owners]
    # Project the charge rows in the same normalized panel basis as the dielectric term.
    for c in charge_rows
        left, right = zeros(length(ranges)), zeros(length(ranges))
        for (i, node) in enumerate(c.nodes)
            p = owners[node]
            left[p] += c.u[i] * d[node] * basis[node]
            right[p] += c.g[i] / roots[p]
        end
        BLAS.ger!(_CHARGE_SHIFT, left, right, coarse)
    end
    return coarse, basis
end

function _gcq_coarse_lu!(matrix)
    previous = BLAS.get_num_threads()
    try
        BLAS.set_num_threads(Threads.nthreads())
        return lu!(matrix)
    finally
        BLAS.set_num_threads(previous)
    end
end

mutable struct _GCQTwoLevelPreconditioner{S, F, T}
    smoother::S
    factor::F
    ranges::Vector{UnitRange{Int}}
    basis::Vector{Float64}
    work::Matrix{Float64}
    timings::T
end

Base.size(M::_GCQTwoLevelPreconditioner) = (length(M.basis), length(M.basis))
Base.size(M::_GCQTwoLevelPreconditioner, k::Integer) = k in (1, 2) ? length(M.basis) : 1
Base.eltype(::_GCQTwoLevelPreconditioner) = Float64

function LinearAlgebra.mul!(y::AbstractMatrix, M::_GCQTwoLevelPreconditioner, x::AbstractMatrix)
    mul!(y, M.smoother, x)
    if size(M.work, 2) != size(x, 2)
        M.work = Matrix{Float64}(undef, length(M.ranges), size(x, 2))
    end
    work = M.work
    _tforeach_checked(eachindex(M.ranges)) do p
        @inbounds for k in axes(x, 2)
            work[p, k] = dot(view(M.basis, M.ranges[p]), view(x, M.ranges[p], k))
        end
    end
    ldiv!(M.factor, work)
    _tforeach_checked(eachindex(M.ranges)) do p
        @inbounds for k in axes(y, 2), i in M.ranges[p]
            y[i, k] += M.basis[i] * work[p, k]
        end
    end
    return y
end

"""
    build_dielectric_box3d_gcq_preconditioner(A, interface;
        constraints=nothing, smoother=:ras, core_size=256, overlap=0.02, halo_cap=256)

Build the additive two-level right preconditioner for
[`solve_dielectric_box3d_gcq_block_constrained`](@ref). Pass the `TensorPanel` interface and
its assembled [`dielectric_operator`](@ref) with [`SCTLFarField`](@ref) and a
[`BlockCorrection`](@ref) near part. Pass the same charge rows as in the solve. Only the
row coefficients matter to the preconditioner. The result owns reusable workspace for serial
applications to blocks in `W^(1/2)`-scaled coordinates.

The coarse basis is one constant density per panel, normalized by the square root of its
quadrature area in the weighted coordinates. It uses the signed-area centroid rule for far
pairs, weighted resolved nodal quadrature for near pairs, and the projected rank-one charge
rows. The dense LU uses `Threads.nthreads()` BLAS threads for the factorization and restores
the caller's setting afterwards. Coarse storage is quadratic and LU work cubic in the panel count.

The default `:ras` smoother uses spatial cores of at most `core_size` nodes with an expanded
bounding box per core. It keeps at most `halo_cap` extra nodes, ordered by distance to the
nearest core node. `overlap` is the expansion in the input geometry units. Its default assumes
coordinates in micrometers on windows a few micrometers across. Each local LU uses one BLAS
thread while the domains run in parallel. `:diag` uses the inverse contrast diagonal and
ignores the RAS parameters. Both smoothers approximate the unconstrained fine operator.
Inspect the result with [`dielectric_preconditioner_stats`](@ref).
"""
function build_dielectric_box3d_gcq_preconditioner(A, interface::DielectricInterface;
                                                  constraints = nothing, smoother::Symbol = :ras,
                                                  core_size::Int = 256, overlap::Real = 0.02, halo_cap::Int = 256)
    started = time_ns()
    interface isa DielectricInterface{TensorPanel{Float64}, Float64} ||
        throw(ArgumentError("the two-level GCQ preconditioner requires a Float64 TensorPanel interface"))
    A isa DielectricOperator && A.far isa SCTLDTFar ||
        throw(ArgumentError("the two-level GCQ preconditioner requires dielectric_operator with SCTLFarField"))
    A.corrections isa BlockCorrection ||
        throw(ArgumentError("the two-level GCQ preconditioner requires a BlockCorrection near part"))
    smoother in (:ras, :diag) || throw(ArgumentError("smoother must be :ras or :diag"))
    if smoother == :ras
        core_size > 0 && halo_cap >= 0 && isfinite(overlap) && overlap >= 0 ||
            throw(ArgumentError("RAS requires positive core_size, nonnegative halo_cap and finite nonnegative overlap"))
    end
    w = all_weights(interface)
    length(w) == A.n && A.n > 0 || throw(DimensionMismatch("the operator and nonempty interface must share a node count"))
    d = sqrt.(abs.(w))
    all(x -> isfinite(x) && x > 0, d) || throw(ArgumentError("interface weights must be finite and nonzero"))
    rows = _block_charge_rows(constraints, w)
    local_inverse = smoother == :ras ? _gcq_ras(A, d, core_size, Float64(overlap), halo_cap) : Diagonal(1 ./ A.diag)
    ranges = panel_column_ranges(interface)
    coarse_assembly_seconds = @elapsed coarse, basis = _gcq_panel_coarse_matrix(A, ranges, d, rows)
    coarse_factor_seconds = @elapsed factor = _gcq_coarse_lu!(coarse)
    timings = (; build_seconds = 1e-9 * (time_ns() - started), coarse_assembly_seconds, coarse_factor_seconds)
    return _GCQTwoLevelPreconditioner(local_inverse, factor, ranges, basis, zeros(length(ranges), 0), timings)
end

"""
    dielectric_preconditioner_stats(preconditioner)

Return `build_seconds`, `coarse_assembly_seconds`, `coarse_factor_seconds`,
`coarse_dimension`, `bytes`, `domains` and `max_domain_nodes`. `bytes` estimates owned storage
including allocated application buffers. It excludes the fine operator and Krylov workspace.
`domains` and `max_domain_nodes` are zero with the diagonal smoother.
"""
function dielectric_preconditioner_stats(M::_GCQTwoLevelPreconditioner)
    blocks = M.smoother isa _GCQRAS ? M.smoother.blocks : ()
    return (; M.timings..., coarse_dimension = length(M.ranges), bytes = Base.summarysize(M),
             domains = length(blocks), max_domain_nodes = maximum(b -> length(b.nodes), blocks; init = 0))
end
