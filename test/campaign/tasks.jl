using DielectricBIE, Test, LinearAlgebra, Serialization

@testset "eval_batch_core propagates lattice_basis on a skewed grid" begin
    # Regression guard for tasks.jl's `lb = ((At[1]/nx, ...), ...)` /
    # `lattice_basis = lb` construction (currently around lines 309-314): every
    # OTHER campaign fixture in this test suite (write_fixture_campaign,
    # system_smooth_lat.toml, etc.) is near-cubic, where ||A_rho||_2 and the
    # min-nearest-neighbour spacing nearly coincide -- so a silent regression to
    # `lattice_basis = nothing` there would pass every existing test. This uses a
    # hexagonal in-plane basis (two primitive vectors at 120 deg, equal length,
    # like the production graphene lattice) instead, where the two `h` estimates
    # genuinely differ (checked below), so a dropped basis is actually detectable.
    #
    # Promoted here (from test/campaign/pipeline.jl, which only runs under
    # BI_RUN_FULL_TESTS=1) so this guard actually executes in CI: measured
    # ~3 s in isolation, well under the default suite's per-file budget.
    nx = ny = nz = 4
    a1 = (1.0, 0.0, 0.0)
    a2 = (-0.5, sqrt(3) / 2, 0.0)          # 120 deg from a1, |a2| == |a1|
    a3 = (0.0, 0.0, 1.0)
    # read_xsf's DATAGRID header vectors span (n-1) steps (closed-endpoint XCrySDen
    # convention); true_cell_vectors rescales by n/(n-1) back up to n .* a_i. This
    # hand-builds the same plain NamedTuple read_xsf returns (nx/ny/nz/origin/A/B/C/
    # values -- see src/utils/xsf_reader.jl) with header vectors (n-1).*a_i, so the
    # recovered true cell vectors come out to exactly n .* a_i and the primitive
    # step vectors are exactly a1, a2, a3 -- no XSF file needed.
    dg_hex = (nx = nx, ny = ny, nz = nz, origin = (0.0, 0.0, 0.0),
              A = (nx - 1) .* a1, B = (ny - 1) .* a2, C = (nz - 1) .* a3,
              values = [exp(-((i - 2.5)^2 + (j - 2.5)^2 + (k - 2.5)^2) / 2.0)
                        for i in 1:nx, j in 1:ny, k in 1:nz])

    At, Bt, Ct = DielectricBIE.true_cell_vectors(dg_hex)
    @test all(isapprox.(At, nx .* a1)) && all(isapprox.(Bt, ny .* a2)) && all(isapprox.(Ct, nz .* a3))
    lb_correct = (Tuple(At ./ nx), Tuple(Bt ./ ny), Tuple(Ct ./ nz))   # what eval_batch_core should compute

    A_mat = hcat(collect(lb_correct[1]), collect(lb_correct[2]), collect(lb_correct[3]))
    h_aniso = LinearAlgebra.opnorm(A_mat, 2)

    insts_hex = Dict(1 => OrbitalInstance(1, 1, (0, 0, 0)),
                      2 => OrbitalInstance(2, 1, (2, 0, 0)))
    b_hex = assemble_lattice_batch([dg_hex], insts_hex, [(1, 1), (1, 2)]; support_rtol = 1e-6)

    # the isotropic fallback _estimate_source_spacing (min nearest-neighbour distance)
    # a source with no lattice_basis would fall back to -- probed on a basis-less copy
    # of the same points, NOT through eval_batch_core.
    vs_probe = VolumeSource(copy(b_hex.positions), copy(b_hex.weights), b_hex.densities[:, 1])
    h_iso = DielectricBIE._estimate_source_spacing(vs_probe)
    @info "eval_batch_core skewed-grid regression test: h_aniso=$h_aniso h_iso=$h_iso ratio=$(h_aniso / h_iso)"
    @test h_aniso / h_iso > 1.05   # genuinely different -- the property near-cubic fixtures lack

    boxes_hex = [(center = (1.5, 1.5, 1.5), Lx = 8.0, Ly = 8.0, Lz = 8.0)]
    epses_hex = [2.0]
    eps_out_hex = 1.0
    res_hex = solve_dielectric_lattice_batch(boxes_hex, epses_hex, eps_out_hex, b_hex;
        n_quad = 4, rhs_atol = 1e-2, l_ec = 2.0, fmm_tol = 1e-6, gmres_rtol = 1e-8)

    br_hex = DielectricBIE.BatchResult(DielectricBIE.BATCH_FORMAT_VERSION, 1,
        b_hex.pair_ids, b_hex.gidx, b_hex.weights, b_hex.densities,
        res_hex.interface, res_hex.sigma, Dict{String,Any}())
    c_hex = CampaignInput("hex_test", "", String[], OrbitalSpec[], Inf, nothing,
        eps_out_hex, boxes_hex, epses_hex,
        Dict("lhs_tol" => 1e-6, "volume_tol" => 1e-8), 1, 5.0, "")

    targets_hex, store_hex = DielectricBIE._targets_and_store([br_hex], dg_hex)
    pair_ids_out, V_hex, rows_hex, nt_hex = DielectricBIE.eval_batch_core(br_hex, targets_hex, store_hex, dg_hex, c_hex)

    # Reference: hand-build the VolumeSources with the SAME correctly-derived
    # lattice_basis, independently of eval_batch_core's own construction (this is
    # the "assert on the VolumeSources it constructs" the review asked for, done via
    # the observable V rather than by reaching into eval_batch_core's local
    # variables). If tasks.jl's `lattice_basis = lb` regresses to `lattice_basis =
    # nothing`, eval_batch_core's V will diverge from this reference -- a different
    # h means a different Section 3 Fourier box (h_n, L, dk) means a different Phi
    # -- and the comparison below will fail well outside the tight tolerance.
    K = length(br_hex.pair_ids)
    pos_hex = DielectricBIE.grid_positions(dg_hex, br_hex.gidx)
    sources_ref = [VolumeSource(copy(pos_hex), copy(br_hex.weights), br_hex.densities[:, k];
                                lattice_basis = lb_correct) for k in 1:K]
    Φ_ref = evaluate_batch_potential(br_hex.interface, br_hex.sigma, sources_ref, targets_hex.positions;
        lhs_tol = 1e-6, volume_tol = 1e-8, c_pad = c_hex.c_pad,
        screen_boxes = c_hex.boxes, screen_epses = c_hex.epses, screen_eps_out = c_hex.eps_out)
    nP = length(store_hex.pair_ids)
    V_ref = Matrix{Float64}(undef, nP, K)
    for kl in 1:nP, a in 1:K
        V_ref[kl, a] = LinearAlgebra.dot(store_hex.tw[kl], view(Φ_ref, store_hex.t_idx[kl], a))
    end

    flat = flat_box_fixture(br_hex.interface)
    br_old = BatchResult(br_hex.version, br_hex.batch_id, br_hex.pair_ids, br_hex.gidx, br_hex.weights,
                         br_hex.densities, flat, br_hex.sigma, br_hex.stats)
    pairs_old, V_old, rows_old, nt_old = DielectricBIE.eval_batch_core(br_old, targets_hex, store_hex, dg_hex, c_hex)
    @test (pairs_old, rows_old, nt_old) == (pair_ids_out, rows_hex, nt_hex)
    @test V_old ≈ V_hex rtol = 8eps()
    @test pair_ids_out == br_hex.pair_ids
    @test maximum(abs.(V_hex .- V_ref)) < 1e-9 * maximum(abs.(V_ref))
end

include("fixture_campaign.jl")

@testset "prepare: pair-density files and the target set" begin
    mktempdir() do dir
        c = load_campaign(write_fixture_campaign(dir))
        batches = prepare(c)
        @test isempty(pending_batches(c, :prepare))
        @test all(b -> isfile(rho_path(c, b.batch_id)), batches)
        @test isfile(targets_path(c))
        targets = open(deserialize, targets_path(c))
        @test targets.batch_ids == [b.batch_id for b in batches]

        # the files equal the in-memory target set and store of the batches assembled directly
        grids = [t[2] for t in DielectricBIE.load_templates!(c)]
        byid = Dict(ct.id => ct for ct in read_centers(centers_path(c)))
        bs = [assemble_lattice_batch(grids, DielectricBIE._insts_for(byid, s), s.pairs;
                                     support_rtol = c.solve["support_rtol"]) for s in batches]
        t_ref, s_ref = DielectricBIE._targets_and_store(bs, grids[1])
        @test targets.gidx == t_ref.gidx
        @test targets.positions == t_ref.positions
        @test targets.rows == t_ref.rows
        @test issorted(targets.gidx) && allunique(targets.gidx)
        for (k, b) in enumerate(bs)
            @test targets.gidx[targets.rows[k]] == b.gidx            # every row is its grid point
        end
        t2, store = DielectricBIE._load_targets_store(c)
        @test store.pair_ids == s_ref.pair_ids
        @test store.t_idx == s_ref.t_idx
        @test store.tw == s_ref.tw
        @test DielectricBIE._load_targets_store(c)[2] === store        # cached per process

        # a density file rebuilds the assembled batch exactly; its header alone gives the charges
        r = DielectricBIE.load_rho_batch(rho_path(c, batches[1].batch_id))
        lb = DielectricBIE._lattice_batch(r, grids[1])
        for f in (:pair_ids, :gidx, :positions, :weights, :densities, :lattice_basis)
            @test getfield(lb, f) == getfield(bs[1], f)
        end
        h = DielectricBIE.load_rho_header(rho_path(c, batches[1].batch_id))
        @test !haskey(h, :densities)
        @test h.tw_sum == [sum(r.weights .* r.densities[:, k]) for k in eachindex(h.pair_ids)]

        # idempotent; a missing density file is rewritten, the rest kept
        m = mtime(targets_path(c)); m2 = mtime(rho_path(c, batches[2].batch_id))
        rm(rho_path(c, batches[1].batch_id))
        @test pending_batches(c, :prepare) == [batches[1].batch_id]
        prepare(c)
        @test isempty(pending_batches(c, :prepare))
        @test mtime(targets_path(c)) == m && mtime(rho_path(c, batches[2].batch_id)) == m2
        @test DielectricBIE.load_rho_batch(rho_path(c, batches[1].batch_id)).densities == r.densities
    end
end
