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
    for j in 1:2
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
