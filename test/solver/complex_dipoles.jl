# The real ε = 2 marks the dielectric sector on each curve, independent of
# the physical ε used for the powers and the operator.
function _complex_mesh(body, ε, nlev)
    patches, quads = body(2.0)
    powers(c) = edge_density_powers_complex(ε, 1.0; angle = c.angles[only(findall(==(2.0), c.eps))])
    return first(polyhedron_mesh(CurvedGeometry(patches), quads; nlev, n_quad = 6,
                                 corner = :gcq, tol = 1e-8, edge_powers = powers))
end

# A unit density at a close source exercises both sides of the SCTL split.
# For this panel assemble its column independently, replacing near entries
# by the integral rows without subtracting any node rule.
function _check_close_source(A, itf, X, Nr)
    policy = DB.node_rule_policy(A.far)
    @test policy.rcut > 0
    cols = panel_column_ranges(itf)
    k = findfirst(p -> p.kind == :edge, itf.panels)
    B = DB.dt_node_rule_block(itf, k, X, Nr)
    i, j = Tuple(argmax(abs.(B)))
    src = cols[k][j]
    @test norm(X[:, i] - X[:, src]) < policy.rcut
    rows, exact, _ = DB._near_panel_blocks(itf, :dt, X, Nr, DB._node_owners(itf);
        sources = k:k, q = default_near_quadrature(itf), policy, node_rule = false)
    ref = complex.(B[:, j])
    ref[rows[k]] .= exact[k][:, j]
    ref[src] += A.diag[src]
    e = zeros(ComplexF64, size(A, 1))
    e[src] = 1
    @test A * e ≈ ref rtol = 1e-10
end

function _complex_dipoles(body, ε, axes; nlev = 1)
    itf = _complex_mesh(body, ε, nlev)
    np = length(itf.panels)
    A = complex_dielectric_operator(itf, fill(ε, np), ones(np); far = SCTLFarField(tol = 1e-12))
    X, Nr = DB._interface_targets_normals(itf)
    if body === ComplexPolyhedra.tetrahedron && ε == -6 + 0.3im
        _check_close_source(A, itf, X, Nr)
    end
    w = DB.all_weights(itf)
    α = zeros(ComplexF64, 3, 3)
    rtol = body === ComplexPolyhedra.unit_cube ? 1e-10 : 1e-12
    for j in axes
        b = -Nr[j, :]
        σ, st = solve_complex_dielectric(A, b, itf; rtol)
        @test st.wres ≈ norm(w .* (A * σ - b)) / norm(w .* b)
        @test st.wres <= 1e-10
        @test st.solved
        @test st.charge ≈ dot(w, σ)
        if body === ComplexPolyhedra.unit_cube
            @test abs(st.charge) <= 1e-10
        end
        α[:, j] = X * (w .* σ)
        @info "complex dipole" ε nlev j st.niter st.solved st.wres st.relres st.charge dipole=Tuple(α[:, j])
    end
    return α
end
