using DielectricBIE, Krylov, LinearAlgebra, Test
import DielectricBIE as DB

@testset "Normalized constrained block solve" begin
    boxes = [(; center = (x, 0.0, 0.0), Lx = 0.8, Ly = 0.8, Lz = 0.8) for x in (-1.1, 0.0, 1.1)]
    mesh = multi_dielectric_box3d_gcq(boxes, [Inf, 12.0, Inf], 1.0; n_quad = 2, nlev = 0, tol = 1e-3)
    itf = mesh.interface
    A = dielectric_operator(itf; far = SCTLFarField(tol = 1e-12), near = GCQNearQuad(quad_tol = 1e-8))
    rows = box_charge_constraints(mesh, [])
    B = zeros(size(A, 1), 3)
    Q = [0.0 0.0 0.0; 1.0 1e-4 0.0; -1.0 1e-4 0.0]
    tol = 1e-9
    x = solve_dielectric_box3d_gcq_block_constrained(A, B, itf; constraints = rows, charges = Q, rtol = tol)
    @test size(x.sigma) == size(B)
    @test length(x.residuals) == size(B, 2)
    @test maximum(x.residuals) <= tol
    @test x.iterations > 0
    @test iszero(x.sigma[:, 3]) && iszero(x.residuals[3])
    @test iszero(B)
    d = sqrt.(abs.(DB.all_weights(itf)))
    inverse_tau = Diagonal(1 ./ DB._tensor_tau(itf))
    scaled = solve_dielectric_box3d_gcq_block_constrained(A, B, itf; constraints = rows, charges = Q,
                                                               rtol = tol, preconditioner = inverse_tau)
    unscaled = solve_dielectric_box3d_gcq_block_constrained(A, B, itf; constraints = rows, charges = Q,
                                                                 rtol = tol, preconditioner = I)
    @test x.iterations == scaled.iterations
    @test x.iterations <= unscaled.iterations
    for j in 1:2
        @test norm(d .* (x.sigma[:, j] - scaled.sigma[:, j])) <= tol * norm(d .* scaled.sigma[:, j])
        cs = [ChargeConstraint(c.nodes, c.g, c.u, Q[i, j]) for (i, c) in enumerate(rows)]
        ref, stats = solve_dielectric_box3d_gcq(A, B[:, j], itf; rtol = tol / 10, constraints = cs)
        @test stats.solved
        @test norm(d .* (x.sigma[:, j] - ref)) <= 10tol * norm(d .* ref)
    end
    row_values = [ChargeConstraint(c.nodes, c.g, c.u, Q[i, 1]) for (i, c) in enumerate(rows)]
    repeated = solve_dielectric_box3d_gcq_block_constrained(A, B[:, 1:1], itf; constraints = row_values, rtol = tol)
    @test norm(d .* (repeated.sigma[:, 1] - x.sigma[:, 1])) <= 10tol * norm(d .* x.sigma[:, 1])
    @test_throws DimensionMismatch solve_dielectric_box3d_gcq_block_constrained(A, B, itf; constraints = rows, charges = Q[:, 1:2])
    @test_throws ErrorException solve_dielectric_box3d_gcq_block_constrained(A, B, itf; constraints = rows, charges = Q,
                                                                            rtol = tol, itmax = 1)

    threads = BLAS.get_num_threads()
    for smoother in (:ras, :diag)
        M = build_dielectric_box3d_gcq_preconditioner(A, itf; constraints = rows, smoother)
        @test BLAS.get_num_threads() == threads
        computed = solve_dielectric_box3d_gcq_block_constrained(A, B, itf; constraints = rows, charges = Q,
                                                                rtol = tol, preconditioner = M)
        @test maximum(computed.residuals) <= tol
        for j in 1:2
            @test norm(d .* (computed.sigma[:, j] - x.sigma[:, j])) <= 10tol * norm(d .* x.sigma[:, j])
        end
        if smoother == :ras
            @test computed.iterations < unscaled.iterations
        end
        stats = dielectric_preconditioner_stats(M)
        @test stats.coarse_dimension == length(itf.panels)
        @test stats.bytes >= sizeof(Float64) * stats.coarse_dimension^2
        @test stats.build_seconds >= stats.coarse_assembly_seconds + stats.coarse_factor_seconds
        @test smoother == :ras ? 0 < stats.max_domain_nodes <= 512 : stats.domains == 0
    end
    uncorrected = DB.DielectricOperator(A.far, nothing, A.diag, size(A, 1))
    @test_throws ArgumentError build_dielectric_box3d_gcq_preconditioner(uncorrected, itf)
    @test_throws ArgumentError build_dielectric_box3d_gcq_preconditioner(A, itf; smoother = :cluster)

    # Freeze the default unconstrained arithmetic and return type independently of the new API.
    diagonal = Diagonal(2.0 .+ sin.(d))
    old_rhs = hcat(sin.(eachindex(d)), cos.(eachindex(d)))
    p = 1 ./ DB._tensor_tau(itf)
    weighted = d .* old_rhs
    relative = 1e-12 * minimum(norm.(eachcol(weighted))) / norm(weighted)
    Z, old_stats = Krylov.block_gmres(DB._GCQScaledOp(diagonal, d, p ./ d, length(d)), weighted;
                                     rtol = relative, atol = 0.0, itmax = 500, memory = 20)
    old = solve_dielectric_box3d_gcq_block(diagonal, old_rhs, itf)
    @test old isa Tuple{Matrix{Float64}, Int}
    @test isequal(old, (p .* (Z ./ d), old_stats.niter))
end

@testset "Guide three-conductor charge excitations" begin
    boxes = [(; center = (x, 0.0, 0.0), Lx = 0.4, Ly = 0.4, Lz = 0.4) for x in (-0.9, 0.0, 0.9, 1.8)]
    mesh = multi_dielectric_box3d_gcq(boxes, [Inf, Inf, Inf, 4.0], 1.0; n_quad = 2, nlev = 0, tol = 1e-3)

    interface = mesh.interface
    A = dielectric_operator(interface; far = SCTLFarField(tol = 1e-8),
                            near = GCQNearQuad(quad_tol = 1e-6, η_gcq = 0.35, gcq_far = :direction, reuse = false))
    rows = box_charge_constraints(mesh, [])
    Q = zeros(length(rows), 2)
    Q[end-2:end, :] .= [1.0 0.0; 0.0 1.0; -1.0 -1.0]
    M = build_dielectric_box3d_gcq_preconditioner(A, interface; constraints = rows)
    sol = solve_dielectric_box3d_gcq_block_constrained(A, zeros(size(A, 1), 2), interface;
                                                      constraints = rows, charges = Q, preconditioner = M, rtol = 1e-6)
    statistics = dielectric_preconditioner_stats(M)

    # The standalone dielectric comes first, so the final three rows must be the conductors.
    @test length(rows) == 4
    for (row, conductor) in zip(rows[end-2:end], mesh.conductors)
        @test row.nodes == collect(mesh.bodies[findfirst(==(conductor), mesh.clusters)])
    end
    @test size(sol.sigma) == (size(A, 1), 2)
    @test maximum(sol.residuals) <= 1e-6
    @test statistics.coarse_dimension == length(interface.panels)
    measured = [dot(row.g, view(sol.sigma, row.nodes, j)) for row in rows, j in axes(Q, 2)]
    @test maximum(abs, measured - Q) <= 1e-4
end

@testset "Panel projection with resolved near pairs and a charge row" begin
    sources = [0.0 0.2 0.0 0.3; 0 0 0 0; 0 0 0.1 0.1]
    norms = repeat([0.0, 0.0, 1.0], 1, 4)
    weights = [0.3, 0.5, 0.2, -0.4]
    d = sqrt.(abs.(weights))
    ranges = [1:2, 3:4]
    far = (; sources, weights, norms)
    points = [Tuple(x) for x in eachcol(sources)]
    direct = zeros(4, 4)
    DB._sub_node_rule!(direct, points, weights, 1:4, sources, norms, :dt, DB.node_rule_policy(far))
    correction = [0.0 0.0 1.0 0.3; 0.0 0.0 -0.2 0.5; 0.6 0.3 0.0 0.0; 0.4 -0.2 0.0 0.0]
    corrections = (; cols = ranges, rows = [collect(1:4), collect(1:4)], blocks = [correction[:, r] for r in ranges])
    diagonal = [1.1, 1.1, 1.4, 1.4]
    charge = ChargeConstraint([1, 2, 4], [0.2, 0.1, 0.3], [1.0, 1.0, 1.0], 0.0)
    A = (; n = 4, diag = diagonal, far, corrections)
    C, basis = DB._gcq_panel_coarse_matrix(A, ranges, d, [charge])
    P = [i in r ? basis[i] : 0.0 for i in 1:4, r in ranges]
    full = Diagonal(diagonal) - direct + correction
    full[charge.nodes, charge.nodes] += DB._CHARGE_SHIFT .* (charge.u * charge.g')
    @test P' * P ≈ Matrix{Float64}(I, 2, 2)
    @test C ≈ P' * (d .* full ./ d') * P rtol = 1e-12

    # Empty source panels are dropped by BlockCorrection, so a block's index is not a panel ID.
    c22 = [0.2 0.1; -0.4 0.7]
    compressed = (; cols = [3:4], rows = [[3, 4]], blocks = [c22])
    before, _ = DB._gcq_panel_coarse_matrix(merge(A, (; corrections = nothing)), ranges, d, [charge])
    after, _ = DB._gcq_panel_coarse_matrix(merge(A, (; corrections = compressed)), ranges, d, [charge])
    @test after - before ≈ [0.0 0.0; 0.0 dot(abs.(weights[3:4]), c22 * ones(2)) / sum(abs, weights[3:4])]
end

@testset "Bounded closest-node overlap and BLAS restoration" begin
    points = [0.0 0.02 -0.01 0.14 0.121; 0 0 0 0 0; 0 0 0 0 0]
    @test DB._gcq_overlapping_domains(points, [[2, 5]], 0.05, 2) == [[1, 2, 4, 5]]
    @test DB._gcq_overlapping_domains(points, [[2, 5]], 0.05, 0) == [[2, 5]]
    threads = BLAS.get_num_threads()
    @test_throws SingularException DB._gcq_coarse_lu!(zeros(2, 2))
    @test BLAS.get_num_threads() == threads
end
