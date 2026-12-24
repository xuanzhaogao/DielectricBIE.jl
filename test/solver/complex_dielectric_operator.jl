using DielectricBIE
import DielectricBIE as DB
using LinearAlgebra, Random, Test

isdefined(@__MODULE__, :ComplexPolyhedra) || include("complex_polyhedra.jl")

# Give the other operator the same far evaluator. Its builder independently
# assembles the real correction using that evaluator's node-pair policy.
struct _FixedComplexTestFar{F} <: DB.FarField
    evaluator::F
end
DB.far_field_operator(f::_FixedComplexTestFar, ::DielectricInterface) = f.evaluator

@testset "complex operator on a curved panel" begin
    gl = gl_tensor_rule(4)
    panel = CurvedPanel((0.0, 0.0, 0.0), (u, v) -> (u, v, (u^2 + v^2) / 4), gl, gl)
    itf = DielectricInterface([panel], [2.0], [1.0])
    near = GCQNearQuad(admission = :tensor)
    A = complex_dielectric_operator(itf, [-6 + 0.3im], [1.0]; near)
    try
        # Curved Dᵀ uses the same blocks as the public sparse correction.
        ref = BlockCorrection(near_corrections(near, itf), itf)
        @test A.corrections isa BlockCorrection
        @test A.corrections.rows == ref.rows
        @test isequal(A.corrections.blocks, ref.blocks)
    finally
        close(A.far.fmm)
    end
end

@testset "complex dielectric block and solve" begin
    # Two opposite GL panels of the cube, with different physical contrasts.
    patches, quads = ComplexPolyhedra.unit_cube(2.0)
    m, _, _ = polyhedron_mesh(CurvedGeometry(patches), quads; nlev = 0, n_quad = 2)
    itf = DielectricInterface(m.panels[[1, 5]], fill(2.0, 2), ones(2))
    A = complex_dielectric_operator(itf, [-2 + 0.3im, 3 + 0.1im], ones(2); far = SCTLFarField(tol = 1e-12))
    x = randn(MersenneTwister(5), ComplexF64, DB.num_points(itf))
    @test A * Diagonal(x) ≈ A * Matrix(Diagonal(x))
    σ, stats = solve_complex_dielectric(A, A * x, itf)
    @test stats.solved
    @test σ ≈ x rtol = 1e-10
    @test stats.wres <= 1e-11
    z, st = solve_complex_dielectric(A, zero(x), itf; scaling_power = 0.75, memory = 2)
    @test st.solved && iszero(st.wres) && iszero(st.relres) && iszero(z)
    @test_throws ArgumentError solve_complex_dielectric(A, x, itf; memory = 0)
    @test_throws ArgumentError solve_complex_dielectric(A, x, itf; scaling_power = NaN)
    for rtol in (Inf, NaN, -1.0, 0.0, 1.0, 2.0)
        @test_throws ArgumentError solve_complex_dielectric(A, x, itf; rtol)
    end
    _, st32 = solve_complex_dielectric(A, x, itf; rtol = 1f-8)
    @test st32.solved && st32.wres <= 1e-8
end

@testset "close pairs on a unit cube" begin
    opts = (; nlev = 1, n_quad = 2, corner = :gl, tol = 1e-12)
    @testset "$mesher, ε = $ε" for (mesher, ε) in ((:box, -3 + 0.02im), (:polyhedron, -1.05 + 0.005im))
        powers = edge_density_powers_complex(ε, 1.0)
        if mesher === :box
            rule = complex_edge_gcq_rule(powers; tol = opts.tol)
            itf = single_dielectric_box3d_gcq(1.0, 1.0, 1.0, 2.0, 1.0; opts..., rule)
        else
            patches, quads = ComplexPolyhedra.unit_cube(2.0)
            itf, rules, _ = polyhedron_mesh(CurvedGeometry(patches), quads; opts..., edge_powers = c -> powers)
            # Just above the former activation threshold.
            @test minimum(only(values(rules)).x) > cbrt(eps())
        end
        np = length(itf.panels)
        A = complex_dielectric_operator(itf, fill(ε, np), ones(np); far = SCTLFarField(tol = 1e-12))
        @test DB.node_rule_policy(A.far).rcut > 0
        _, Nr = DB._interface_targets_normals(itf)
        _, st = solve_complex_dielectric(A, -Nr[3, :], itf; rtol = 1e-12, itmax = 1100)
        @info "close cube" mesher ε st.niter st.solved st.wres
        @test st.solved
        @test st.wres <= 1e-11
    end
end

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

@testset "complex dielectric operator" begin
    patches, quads = ComplexPolyhedra.unit_cube(2.0)
    g = CurvedGeometry(patches)
    opts = (; nlev = 1, n_quad = 6, tol = 1e-8, corner = :gcq)
    far = SCTLFarField(tol = 1e-12)
    ε = -2 + 0.3im
    @testset "complex contrasts" begin
        @test dielectric_tau(ε, 1) ≈ (1 + ε) / (2 * (1 - ε))
        @test dielectric_tau(2, ε) ≈ (ε + 2) / (2 * (ε - 2))
        # A normwise comparison misses cancellation in the real component.
        τeq = dielectric_tau(1 + 1e-8im, 1)
        τcomp = dielectric_tau(-1 + 1e-8im, 1)
        @test real(τeq) ≈ -0.5
        @test imag(τeq) ≈ 1e8
        @test real(τcomp) ≈ -1.25e-17
        @test imag(τcomp) ≈ 2.5e-9
        @test_throws ArgumentError dielectric_tau(ε, ε)
        @test_throws ArgumentError dielectric_tau(ε, -ε)
        @test_throws ArgumentError dielectric_tau(Inf, ε)
        @test_throws ArgumentError dielectric_tau(ε, complex(NaN))
    end
    @testset "cache key" begin
        p = edge_density_powers_complex(ε, 1.0)
        q = complex.(real.(p), 2 .* imag.(p))
        calls = Ref(0)
        function choose(c)
            @test !c.smooth
            calls[] += 1
            return isodd(calls[]) ? p : q
        end
        itf, cache, powers = polyhedron_mesh(g, quads; opts..., edge_powers = choose)
        @test calls[] == count(c -> !c.smooth, g.curves)
        @test filter(!isempty, powers) == [isodd(k) ? p : q for k in 1:calls[]]
        key(v) = (round.(real.(v); digits = 12), round.(imag.(v); digits = 12))
        @test length(cache) == 2
        @test cache[key(p)] !== cache[key(q)]
        for v in (p, q)
            @test any(P -> P.kind == :edge && P.ru === cache[key(v)], itf.panels)
        end
        for kw in ((; edge = :gl), (; density_tol = 1e-8), (; ninterp = 16))
            @test_throws ArgumentError polyhedron_mesh(g, quads; opts..., kw..., edge_powers = choose)
        end
    end

    itf, rules, powers = polyhedron_mesh(g, quads; opts...)
    @testset "real fallback" begin
        m, r, p = polyhedron_mesh(g, quads; opts..., edge_powers = c -> nothing)
        @test p == powers
        @test keys(r) == keys(rules)
        @test DB.all_weights(m) == DB.all_weights(itf)
        edge = findfirst(c -> !c.smooth, g.curves)
        mixed(c) = c === g.curves[edge] ? ComplexF64.(powers[edge]) : nothing
        _, both, pm = polyhedron_mesh(g, quads; opts..., edge_powers = mixed)
        @test length(both) == 2
        @test pm[edge] isa Vector{ComplexF64}
        @test all(k -> k == edge || pm[k] isa Vector{Float64}, eachindex(pm))

        # On a mixed mesh qmax cuts only the real junction rules.
        _, cut, _ = polyhedron_mesh(g, quads; opts..., edge_powers = mixed, qmax = 12)
        rr = cut[only(keys(rules))]
        @test maximum(DB.gcq_global_interp(rr).q .+ rr.pw) <= 12 + 1e-9
        ck = only(k for k in keys(both) if k isa Tuple)
        @test cut[ck].x == both[ck].x
        @test cut[ck].w == both[ck].w
    end

    @testset "complex apply" begin
        np = length(itf.panels)
        ein = [(ε, -4 + 0.3im, 3 + 0.1im)[mod1(k, 3)] for k in 1:np]
        @test_throws DimensionMismatch complex_dielectric_operator(itf, ein, ones(np - 1); far)
        @test_throws ArgumentError complex_dielectric_operator(itf, fill(-1.0, np), ones(np); far)
        A = complex_dielectric_operator(itf, ein, ones(np); far)
        Ar = dielectric_operator(itf; far)
        # The default complex operator withholds close pairs on this mesh.
        # Test both summation orders against their matching real operators.
        @test DB.node_rule_policy(A.far).rcut > 0
        split = dielectric_operator(itf; far = _FixedComplexTestFar(A.far))
        plain = complex_dielectric_operator(itf, ein, ones(np); far = _FixedComplexTestFar(Ar.far))
        τ = reduce(vcat, [fill((1 + e) / (2 * (1 - e)), DB.num_points(P)) for (e, P) in zip(ein, itf.panels)])
        @test A isa ComplexDielectricOperator
        @test A.diag ≈ τ
        @test size(A) == size(Ar)
        @test eltype(A) == ComplexF64
        X = randn(MersenneTwister(1), ComplexF64, DB.num_points(itf), 3)
        for (op, R) in ((A, split), (plain, Ar)), x in (X, X[:, 1])
            ref = R * real(x) + im * (R * imag(x)) + (τ - R.diag) .* x
            @test norm(op * x - ref) / norm(ref) <= 1e-14
            y = similar(x)
            @test mul!(y, op, x) === y
            @test norm(y - ref) / norm(ref) <= 1e-14
        end
    end

    @testset "real ε reproduces the real pipeline" begin
        Xr, Nr = DB._interface_targets_normals(itf)
        Ar = dielectric_operator(itf; far)
        σr, sr = solve_dielectric_box3d_gcq(Ar, -Nr[3, :], itf; constraints = nothing)
        @test sr.solved
        αr = dot(DB.all_weights(itf) .* Xr[3, :], σr)
        hook(c) = ComplexF64.(DB._junction_density_powers(c.angles, c.eps; gmax = 20.0))
        m, _, _ = polyhedron_mesh(g, quads; opts..., edge_powers = hook)
        A = complex_dielectric_operator(m, m.eps_in, m.eps_out; far)
        X, N = DB._interface_targets_normals(m)
        b = -N[3, :]
        σ, st = solve_complex_dielectric(A, b, m)
        σ0, st0 = solve_complex_dielectric(A, b, m; precondition = false)
        @test st.solved && st0.solved
        @test st.relres ≈ norm(A * σ - b) / norm(b)
        w = DB.all_weights(m)
        @test st.wres ≈ norm(w .* (A * σ - b)) / norm(w .* b)
        @test max(st.wres, st0.wres) <= 1e-11
        σh, sth = solve_complex_dielectric(A, b, m; scaling_power = 0.5, memory = 10)
        d = sqrt.(abs.(w))
        @test sth.wres ≈ norm(d .* (A * σh - b)) / norm(d .* b)
        @test sth.solved && sth.wres <= 1e-11
        @test σ ≈ σ0 rtol = 1e-10
        α = dot(DB.all_weights(m) .* X[3, :], σ)
        @test α ≈ αr rtol = 1e-9
        @info "real reduction" α αr st.relres st0.relres st.wres st0.wres
    end

    @testset "small cube complex" begin
        α = _complex_dipoles(ComplexPolyhedra.unit_cube, ε, 1:3)
        @test imag(α[3, 3]) > 0
        @test maximum(abs, diag(α) .- α[3, 3]) <= 1e-8 * abs(α[3, 3])
        @test maximum(abs, α - Diagonal(diag(α))) < 1e-10 * abs(α[3, 3])
        αc = _complex_dipoles(ComplexPolyhedra.unit_cube, conj(ε), 3:3)
        @test αc[3, 3] ≈ conj(α[3, 3]) rtol = 1e-12
    end
    @testset "strong edge singularity" begin
        # The old split lost digits cancelling very large near node terms
        # even when the implicit GMRES residual was small.
        _complex_dipoles(ComplexPolyhedra.tetrahedron, -6 + 0.3im, 1:3)
    end
    @testset "reciprocity" begin
        asym = map(1:3) do nlev
            α = _complex_dipoles(ComplexPolyhedra.tetrahedron, ε, 1:3; nlev)
            norm(α - transpose(α)) / norm(α)
        end
        @info "tetrahedron reciprocity" asym
        @test asym[3] <= asym[1] / 4
        @test asym[3] <= 1e-5
    end
end
