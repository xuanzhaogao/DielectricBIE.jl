using DielectricBIE
import DielectricBIE as BI
using LinearAlgebra
using Test

@testset "edge GCQ rule" begin
    # right-angle dielectric edge: density powers {2m ± q} ∪ {2m+1}, q = (2/π) asin(λ/2)
    for ε in (2.0, 10.0, 200.0)
        λ = (ε - 1) / (ε + 1)
        q = 2 / π * asin(λ / 2)
        p = edge_density_powers(ε, 1.0; gmax = 4.0)
        @test p[1] ≈ -q atol = 1e-10
        @test p[2] ≈ q atol = 1e-10
        @test any(x -> abs(x - 1) < 1e-8, p)        # double root γ = 2 is found
        @test any(x -> abs(x - (2 - q)) < 1e-9, p)
    end
    # the weighted rule integrates its whole family, has positive weights
    r = edge_gcq_rule(10.0, 1.0; tol = 1e-10)
    @test edge_gcq_family_error(r) < 1e-9
    @test all(r.w .> 0)
    @test all(0 .< r.x .< 1)
    @test sum(r.w) ≈ 1 atol = 1e-10                 # ∫₀¹ 1 = 1 (s⁰ is in the family)
    # interpolation matrix reproduces a family member on the fine grid
    p1 = r.pw
    f(s) = s^p1 * (1 + 0.3s) + s^(-p1) - 0.2s^2
    xf = reduce(vcat, [(a + b) / 2 .+ (b - a) / 2 .* r.z0 for (a, b) in r.segs])
    vf = r.P * f.(r.x)
    @test maximum(abs.(vf .* xf .^ p1 .- f.(xf)) ./ abs.(f.(xf))) < 1e-6
    # a power below -1/2 (four-material junction) still gives an accurate rule
    pj = junction_powers(fill(π / 2, 4), [1.0, 50.0, 2.0, 10.0]; gmax = 12.0) .- 1
    @test pj[1] < -0.5
    rj = edge_gcq_rule(pj; tol = 1e-10)
    @test edge_gcq_family_error(rj) < 1e-9
    # qmax: the family is set by the largest exponent; extra powers below gmax add nothing
    d2 = edge_density_powers(10.0, 1.0; gmax = 2.0); d20 = edge_density_powers(10.0, 1.0; gmax = 20.0)
    ra = edge_gcq_rule(d2; tol = 1e-12, qmax = 10.3); rb = edge_gcq_rule(d20; tol = 1e-12, qmax = 10.3)
    @test maximum(ra.pows) <= 10.3 && ra.pows ≈ rb.pows && ra.x ≈ rb.x
    @test edge_gcq_family_error(ra) < 1e-11
    # right-angle junctions keep the γ ∈ {2m ± γ1} ∪ {2m} structure
    γs = junction_powers(fill(π / 2, 4), [1.0, 50.0, 2.0, 10.0]; gmax = 13.0)
    γs = γs[γs .<= 11.5]
    ex = sort(vcat([2m + s * γs[1] for m in 0:6 for s in (-1, 1) if 0 < 2m + s * γs[1] <= 11.5], 2.0 .* (1:5)))
    @test length(γs) == length(ex) && maximum(abs.(γs .- ex)) < 1e-8
    # nearly coincident simple roots (γ1 ≈ 1, so γ1 and 2 - γ1 share one grid cell):
    # low contrast, and a seam between two nearly equal permittivities
    classes(γ1, gmax) = sort(vcat([2m + s * γ1 for m in 0:ceil(Int, gmax / 2) for s in (-1, 1)
                                   if 0 < 2m + s * γ1 <= gmax], 2.0 .* (1:floor(Int, gmax / 2))))
    for ε in (1.0001, 1.00001)
        λ = (ε - 1) / (ε + 1)
        q = 2 / π * asin(λ / 2)
        γ = filter(<=(5.9), edge_density_powers(ε, 1.0; gmax = 6.0) .+ 1)
        @test γ[1] ≈ 1 - q rtol = 1e-6
        @test length(γ) == length(classes(1 - q, 5.9)) && maximum(abs.(γ .- classes(1 - q, 5.9))) < 1e-9
    end
    # a repeated junction comes from the cache, as the caller's own copy
    jp() = junction_powers([π, π / 2, π / 2], [1.0, 2.0, 7.0]; gmax = 6.0)
    ja = jp(); jb = jp()
    @test jb == ja && jb !== ja &&
          BI.JUNCTION_POWERS_CACHE[([π, π / 2, π / 2], [1.0, 2.0, 7.0], 6.0, :chebyshev, 200_000)] == ja
    jb[1] = 0.0
    @test jp()[1] == ja[1]
    # concurrent first calls for one junction: equal results, each the caller's own copy, one cache entry
    n0 = length(BI.JUNCTION_POWERS_CACHE)
    js = fetch.([Threads.@spawn junction_powers([π, 0.7, π - 0.7], [1.0, 3.0, 5.0]; gmax = 4.0) for _ in 1:32])
    @test all(==(js[1]), js) && allunique(objectid.(js)) && length(BI.JUNCTION_POWERS_CACHE) == n0 + 1
    # Chebyshev proxy rootfinding (the default) and the grid search polish on the same cells, so they find the same
    # roots, bitwise: double roots (right-angle junctions), nearly coincident simple roots (low contrast, a seam of
    # nearly equal permittivities), high contrast, a conducting sector, and four materials at general openings
    for (a, e, gm) in (([2π - 1.0, 1.0], [1.0, 10.0], 20.0), (fill(π / 2, 4), [1.0, 50.0, 2.0, 10.0], 13.0),
                       (fill(π / 2, 4), [1.0, 1e3, 1.0, 1e3], 12.0), ([3π / 2, π / 2], [1.0, 1.00001], 6.0),
                       ([π, π / 2, π / 2], [1.0, 10.0, 10.001], 6.0), ([π / 2, π, π / 2], [10.0, 1.0, Inf], 12.0),
                       ([0.4, 1.3, 2.1, 2π - 3.8], [3.0, 0.2, 40.0, 1.0], 10.0))
        @test junction_powers(a, e; gmax = gm) == junction_powers(a, e; gmax = gm, method = :grid)
    end
    @test_throws ArgumentError junction_powers([π, π], [1.0, 2.0]; method = :nope)
    # the allocation-free determinant of the root finder is bitwise theta_ODE_det (dielectric, four sectors, PEC)
    for (a, e) in (([2π - 1.0, 1.0], [1.0, 10.0]), (fill(π / 2, 4), [1.0, 50.0, 2.0, 10.0]),
                   ([π / 2, π, π / 2], [10.0, 1.0, Inf]))
        d = BI.ThetaODEDet(a[1:end-1], e)
        @test all(d(g) === BI.theta_ODE_det(a[1:end-1], e, g) for g in range(0.0, 13.0, length = 5001))
    end
    γn = filter(<=(5.9), junction_powers([π, π / 2, π / 2], [1.0, 10.0, 10.001]; gmax = 6.0))
    @test 1 - 1e-4 < γn[1] < 1
    @test length(γn) == length(classes(γn[1], 5.9)) && maximum(abs.(γn .- classes(γn[1], 5.9))) < 1e-9
    # p1 → -1 (checkerboard edge at contrast ~1e6): graded grid, nodes kept off the edge
    rs = edge_gcq_rule([-0.999, 0.999, 1.0]; tol = 1e-12, qmax = 12.0)
    @test edge_gcq_family_error(rs) < 1e-10
    @test rs.x[1] > 1e-12
    @test_throws ArgumentError edge_gcq_rule([-0.5]; grid = :nope)
    ra2 = edge_gcq_rule(d2; tol = 1e-12, qmax = 10.3, grid = :adaptive)
    @test length(ra2.x) == length(ra.x) && edge_gcq_family_error(ra2) < 1e-11
end

@testset "GCQ nodes, weights and density map are independent of BLAS threads" begin
    previous = BLAS.get_num_threads()
    try
        curved = edge_density_powers(4.0, 1.0; gmax = 20.0)
        wedge = edge_density_powers(4.0, 1.0; angle = π / 3)
        planar = BI._junction_density_powers([π / 2, 3π / 2], [4.0, 1.0]; gmax = 20.0)
        for (powers, tol, grid_tol, counts) in ((curved, 1e-12, nothing, (4,)),
                (planar, 1e-10, 1e-10, (4,)), (wedge, 1e-12, nothing, (3, 5)))
            BLAS.set_num_threads(1)
            serial = edge_gcq_rule(powers; tol, grid_tol)
            for count in counts
                BLAS.set_num_threads(count)
                threaded = edge_gcq_rule(powers; tol, grid_tol)
                @test reinterpret(UInt64, serial.x) == reinterpret(UInt64, threaded.x)
                @test reinterpret(UInt64, serial.w) == reinterpret(UInt64, threaded.w)
                @test reinterpret(UInt64, serial.P) == reinterpret(UInt64, threaded.P)
            end
        end
    finally
        BLAS.set_num_threads(previous)
    end
end

@testset "edge GCQ rule without the integer powers" begin
    # the edge of a regular tetrahedron (opening arccos(1/3), an irrational multiple of π): no density power is an
    # integer; integers = false drops exactly the chain s^n, n = 0..nsmooth (study 109 of dielectric_edge_singularity)
    p = edge_density_powers(10.0, 1.0; angle = acos(1 / 3), gmax = 8.0)
    @test minimum(abs.(p .- round.(p))) > 1e-2
    ri = edge_gcq_rule(p; tol = 1e-10); rn = edge_gcq_rule(p; tol = 1e-10, integers = false)
    pi9, pn9 = round.(ri.pows, digits = 9), round.(rn.pows, digits = 9)
    @test issubset(pn9, pi9) && sort(setdiff(pi9, pn9)) == collect(0.0:20.0)
    @test length(rn.x) <= length(ri.x) && edge_gcq_family_error(rn) < 1e-9
    # its span does not hold the constant (the RHS refinement tests the RHS by Gauss-Legendre, `_rhs_test_rule`)
    one_err(r) = (xf = reduce(vcat, [(a + b) / 2 .+ (b - a) / 2 .* r.z0 for (a, b) in r.segs]); m = 0.05 .<= xf .<= 0.95;
                  maximum(abs, ((r.P * ones(length(r.x))) .* xf .^ r.pw .- 1)[m]))
    @test one_err(ri) < 1e-8 && one_err(rn) > 1e-7
    # the default keeps them; without them the constant is integrated only approximately (not in the family)
    @test edge_gcq_rule(p; tol = 1e-10, integers = true).x == ri.x
    @test 1e-12 < abs(sum(rn.w) - 1) < 1e-3 && abs(sum(ri.w) - 1) < 1e-12
end

@testset "universal GCQ rule" begin
    pmin = -0.3
    ru = universal_gcq_rule(pmin; qmax = 12.0, tol = 1e-12)
    @test ru.pw == pmin && sum(abs, ru.w) < 1.01      # a few small negative weights, no cancellation
    # exponents off the family's grid, anywhere in [pmin, 10], and the log terms of a varying power
    qs = range(pmin + 0.00037, 10 - 0.0037, length = 97)
    @test maximum(abs(sum(ru.w .* ru.x .^ q) * (q + 1) - 1) for q in qs) < 1e-10
    for q in (pmin, pmin + 0.123, 0.4567)       # ∫₀¹ s^q log s = -1/(q+1)², ∫₀¹ s^q log² s = 2/(q+1)³
        @test sum(ru.w .* ru.x .^ q .* log.(ru.x)) * (q + 1)^2 ≈ -1 atol = 1e-9
        @test sum(ru.w .* ru.x .^ q .* log.(ru.x) .^ 2) * (q + 1)^3 / 2 ≈ 1 atol = 1e-8
    end
    @test minimum(ru.x) >= 1e-10                       # the default node floor
    @test minimum(universal_gcq_rule(pmin; qmax = 12.0, tol = 1e-12, floor = 0.0).x) < 1e-15
    @test_throws ArgumentError universal_gcq_rule(-1.0)
end

@testset "grid_tol = tol: the fine grid resolves the family to tol" begin
    # every regularised component s^q of the family is interpolated by its fine cell's 14-point polynomial to tol
    # (polyhedron_mesh's default); edge_gcq_rule's own default keeps the bare dyadic grid
    for (ε, tol) in ((Inf, 1e-12), (10.0, 1e-10))
        r = edge_gcq_rule(ε, 1.0; tol, grid_tol = tol)
        c = BI.gcq_certificate(r)
        @test c["grid_tol"] == tol
        @test c["component_resolution"] <= tol
        r0 = edge_gcq_rule(ε, 1.0; tol)
        @test !haskey(BI.gcq_certificate(r0), "grid_tol")
        @test length(r.segs) > length(r0.segs)
        @test edge_gcq_family_error(r) < 10tol
    end
    # density_tol sets grid_tol = density_tol / 10 unless given
    rd = edge_gcq_rule(Inf, 1.0; tol = 1e-8, density_tol = 1e-8)
    @test BI.gcq_certificate(rd)["grid_tol"] == 1e-9
end

@testset "zero-permittivity sector powers" begin
    # At a flat wall the two dielectrics reflect in the wall. Both the interior
    # Neumann arc and the exterior Dirichlet arc have integer powers.
    angles = [π, π / 2, π / 2]
    epses = [0.0, 2.6, 5.0]
    powers = junction_powers(angles, epses; gmax = 5.9)
    @test powers ≈ 1:5 atol = 1e-10
    @test junction_powers([angles[2:3]; angles[1]], [epses[2:3]; 0.0]; gmax = 5.9) ≈ powers
    @test junction_powers(angles, epses; gmax = 5.9, method = :grid) ≈ powers
    rule = edge_gcq_rule(powers .- 1; tol = 1e-10)
    @test abs(rule.pw) < 1e-10
    @test edge_gcq_family_error(rule) < 1e-9

    # A convex right-angle Neumann corner is smooth inside. Its exterior
    # reentrant Dirichlet arc contributes γ = 2k/3 to the layer density.
    @test junction_powers([π / 2, 3π / 2], [2.6, 0.0]; gmax = 3.9) ≈ (2 / 3) .* (1:5)
    # A dielectric quadrant between a PEC and a zero-flux wall has mixed
    # conditions, with odd interior powers and even exterior powers here.
    @test junction_powers([π / 2, π / 2, π], [3.9, 0.0, Inf]; gmax = 5.9) ≈ 1:5
    # A dielectric seam inside an arc with mixed conditions changes its
    # lowest power: cos²(γπ/2) - (ε₁/ε₂)sin²(γπ/2) vanishes.
    mixed = junction_powers(fill(π / 2, 4), [0.0, 2.6, 5.0, Inf]; gmax = 3.9)
    @test first(mixed) ≈ (2 / π) * atan(sqrt(5.0 / 2.6)) atol = 1e-10
end

@testset "zero-flux wall layer junction resolves logarithms" begin
    boxes = [(; center = (0.5, 0.5, z), Lx = 1.0, Ly = 1.0, Lz = 0.5) for z in (0.25, 0.75)]
    opts = (; nlev = 0, n_quad = 4, tol = 1e-10)
    grid = multi_dielectric_box3d_gcq(boxes, [2.6, 5.0], 0.0; opts...)
    merged = merged_dielectric_box3d_gcq(boxes, [2.6, 5.0], 0.0; opts..., grade = Inf)
    for mesh in (grid, merged)
        rules = [abs(panel.eu[3]) == 1 ? panel.ru : panel.rv for panel in mesh.interface.panels
                 if panel.normal == (-1.0, 0.0, 0.0) && panel.anchor[3] == 0.5]
        @test length(rules) == 4
        @test all(r -> abs(dot(r.w, log.(r.x)) + 1) < 1e-8, rules)
        @test all(p -> all(isfinite, p.weights), mesh.interface.panels)
        @test source_permittivity(mesh, (2.0, 0.5, 0.5)) == 0.0
    end
    function junction_rules(mesh)
        rules = Set()
        for p in mesh.interface.panels
            a = p.anchor .+ p.o
            for (rule, edge) in ((p.ru, p.Lv .* p.ev), (p.rv, p.Lu .* p.eu))
                BI.is_gcq(rule) || continue
                b = a .+ edge
                powers = BI.gcq_global_interp(rule).q
                push!(rules, (minmax(a, b), rule.pw, Tuple(powers), length(rule.x), Tuple(rule.x), Tuple(rule.w)))
            end
        end
        return rules
    end
    @test !isempty(junction_rules(grid))
    @test junction_rules(merged) == junction_rules(grid)
end
