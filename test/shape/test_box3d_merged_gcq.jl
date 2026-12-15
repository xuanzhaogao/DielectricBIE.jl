using DielectricBIE
using LinearAlgebra
using Test

merged_box(lo, hi) = (center = (lo .+ hi) ./ 2, Lx = hi[1] - lo[1],
                      Ly = hi[2] - lo[2], Lz = hi[3] - lo[3])

# Tile each wired layer locally. The conductor replaces the dielectric of its own layer.
function merged_layout(kind; width = kind == :dense ? 2.0 : 4.0)
    boxes = typeof(merged_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)))[]
    epses = Float64[]
    scale = (width / 4, width / 4, 1.0)
    add(lo, hi, e) = (push!(boxes, merged_box(lo .* scale, hi .* scale)); push!(epses, e))
    layer(z0, z1, e) = add((-2.0, -2.0, z0), (2.0, 2.0, z1), e)
    function wires(z0, z1, lengths, spans, along_x)
        # Each wire has its own strip. Extend the strip only to that wire's ends.
        transverse = [-2.0; vec(collect(Iterators.flatten(spans))); 2.0]
        put(a, b, c, d, e) = along_x ? add((a, c, z0), (b, d, z1), e) :
                                      add((c, a, z0), (d, b, z1), e)
        for i in 1:length(transverse)-1
            c, d = transverse[i], transverse[i+1]
            if isodd(i)
                put(-2.0, 2.0, c, d, 2.6)
            else
                a, b = lengths[i ÷ 2]
                put(-2.0, a, c, d, 2.6)
                put(a, b, c, d, Inf)
                put(b, 2.0, c, d, 2.6)
            end
        end
    end

    spans(centers, width) = [(c - width / 2, c + width / 2) for c in centers]
    layer(0.0, 0.1, Inf)
    layer(0.1, 0.3, 2.6)
    layer(0.3, 0.34, 5.0)
    layer(0.34, 0.56, 2.6)
    layer(0.56, 0.6, 5.0)
    if kind == :dense
        wires(0.6, 0.82, [(-1.85 + 0.013i, 1.45 + 0.021i) for i in 1:17],
              spans(range(-1.75, 1.75; length = 17), 0.055), true)
    else
        layer(0.6, 0.68, 2.6)
        centers = kind == :crossing ? (-0.28:0.14:0.28) : (-0.14:0.14:0.14)
        wires(0.68, 0.82, fill((-1.0, 1.0), length(centers)), spans(centers, 0.07), true)
    end
    layer(0.82, 0.86, 5.0)
    if kind == :crossing
        wires(0.86, 1.08, fill((-1.0, 1.0), 5), spans(-0.28:0.14:0.28, 0.07), false)
    elseif kind == :dense
        wires(0.86, 1.08, [(-1.73 + 0.151i, -1.64 + 0.151i) for i in 1:21],
              spans(range(-1.83, 1.69; length = 21), 0.045), false)
    else
        layer(0.86, 1.08, 2.6)
    end
    layer(1.08, 1.12, 5.0)
    if kind == :dense
        # The top wires occupy only the bottom of the thick cap.
        wires(1.12, 1.26, fill((-1.0, 1.0), 3), spans(-0.17:0.17:0.17, 0.07), true)
        layer(1.26, 3.44, 2.6)
    else
        layer(1.12, 3.44, 2.6)
    end
    return boxes, epses
end

function merged_body_clusters(mesh)
    # The node ranges themselves depend on the quadrature. Check their partition and the ownership
    # of every panel covered by a range.
    offsets = cumsum([0; DielectricBIE.num_points.(mesh.interface.panels)])
    @test reduce(vcat, mesh.bodies) == 1:DielectricBIE.num_points(mesh)
    return [sort(unique(mesh.clusters[findfirst(c -> max(b...) in c, mesh.clusters)]
                        for (k, b) in enumerate(mesh.panel_boxes) if offsets[k] + 1 in body))
            for body in mesh.bodies]
end

function merged_elastance(mesh, boxes; quad_tol = 1e-12, η_gcq = 2.0, gcq_far = :max, reuse = true)
    itf = mesh.interface
    constraints = box_charge_constraints(mesh, PointSource[])
    # box_charge_constraints scales each conductor's free-charge row by its area mean ε.
    # Undo this scaling in the requested charge so each column uses unit physical charge.
    permittivities = map(mesh.conductors) do group
        weighted_area, area = 0.0, 0.0
        for (k, (bi, bo)) in enumerate(mesh.panel_boxes)
            e = bi in group ? itf.eps_out[k] : bo in group ? itf.eps_in[k] : nothing
            e === nothing && continue
            w = sum(itf.panels[k].weights)
            weighted_area += e * w
            area += w
        end
        weighted_area / area
    end
    probes = map(mesh.conductors) do group
        box = boxes[first(group)]
        sides = (box.Lx, box.Ly, box.Lz)
        axis = argmax(sides)
        [collect(Base.setindex(box.center, box.center[axis] + t * sides[axis], axis)) for t in (-0.2, 0, 0.2)]
    end
    X = reduce(hcat, Iterators.flatten(probes))
    A = dielectric_operator(itf; far = SCTLFarField(tol = 1e-9),
                            near = GCQNearQuad(; quad_tol, η_gcq, gcq_far, reuse))
    @info "Elastance near build" panels = length(itf.panels) nodes = size(A, 1) peak_bytes = Sys.maxrss()
    P = potential_operator(GCQPotential(; quad_tol, η_gcq, gcq_far), itf, X)
    E = zeros(length(constraints), length(constraints))
    for j in eachindex(constraints)
        charged = [ChargeConstraint(c.nodes, c.g, c.u, k == j ? inv(permittivities[j]) : 0.0)
                   for (k, c) in enumerate(constraints)]
        σ, stats = solve_dielectric_box3d_gcq(A, zeros(size(A, 1)), itf; constraints = charged, rtol = 1e-9)
        @test stats.solved
        E[:, j] = vec(sum(reshape(P * σ, 3, :); dims = 1)) ./ 3
    end
    return E
end

function merged_elastance_comparison(boxes, epses; orders = (4, 6), nlev = 1, qmax = nothing, near_options...)
    matrices = map((multi_dielectric_box3d_gcq, merged_dielectric_box3d_gcq)) do mesher
        map(orders) do n_quad
            mesh = mesher(boxes, epses, 1.0; nlev, n_quad, tol = 1e-8, qmax)
            merged_elastance(mesh, boxes; near_options...)
        end
    end
    (grid_coarse, grid_fine), (merged_coarse, merged_fine) = matrices
    # Use one denominator for all four changes so the acceptance check compares like quantities.
    scale = norm(grid_fine)
    cross_coarse = norm(grid_coarse - merged_coarse) / scale
    cross_fine = norm(grid_fine - merged_fine) / scale
    grid_change = norm(grid_coarse - grid_fine) / scale
    merged_change = norm(merged_coarse - merged_fine) / scale
    @info "Elastance comparison" orders cross_coarse cross_fine grid_change merged_change
    @test cross_fine <= max(grid_change, merged_change)
    @test cross_fine < cross_coarse
    return matrices
end

function merged_near_peak(kind, mesher)
    boxes, epses = merged_layout(kind)
    # The memory comparison measures construction at a common coarse accuracy in fresh processes.
    # A zero node cutoff is also the policy used by dielectric_operator's default far backend.
    m = mesher(boxes, epses; n_quad = 2, nlev = 2, tol = 1e-4, qmax = 4.0)
    q = GCQNearQuad(quad_tol = 1e-2, η_gcq = 0.5, gcq_far = :direction, reuse = false)
    @info "Near build start" kind mesher panels = length(m.interface.panels) nodes = DielectricBIE.num_points(m)
    C, _ = DielectricBIE._near_block_correction(q, m.interface, :dt; policy = DielectricBIE._NodeRulePolicy(0.0))
    peak = Sys.maxrss()
    @info "Near build complete" kind mesher entries = DielectricBIE.nstored(C) peak
    return peak
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__) && length(ARGS) == 3 && ARGS[1] == "near"
    BLAS.set_num_threads(1)
    mesher = ARGS[3] == "grid" ? multi_dielectric_box3d_gcq : merged_dielectric_box3d_gcq
    println(merged_near_peak(Symbol(ARGS[2]), mesher))
    exit()
end

@testset "merged_structure" begin
    @test isdefined(DielectricBIE, :merged_dielectric_box3d_gcq)
    if isdefined(DielectricBIE, :merged_dielectric_box3d_gcq)
        contact = [(merged_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
                    merged_box(lo, lo .+ 1.0)) for lo in ((1.0, 1.0, 0.0), (1.0, 1.0, 1.0))]
        for (boxes, epses) in (merged_layout.((:three, :crossing, :dense))...,
                              ([contact[1]...], [Inf, Inf]), ([contact[2]...], [Inf, Inf]))
            opts = (; nlev = 0, n_quad = 2, tol = 1e-4)
            grid = multi_dielectric_box3d_gcq(boxes, epses; opts...)
            merged = merged_dielectric_box3d_gcq(boxes, epses; opts...)
            @test merged.conductors == grid.conductors
            @test merged.clusters == grid.clusters
            @test merged_body_clusters(merged) == merged_body_clusters(grid)
        end
        box = [contact[1][1]]
        opts = (; n_quad = 3, tol = 1e-4)
        merged = merged_dielectric_box3d_gcq(box, [2.6], 0.0; opts...)
        @test source_permittivity(merged, (2.0, 0.5, 0.5)) == 0.0
    end
end

@testset "merged_plane_locality_and_grading" begin
    a = merged_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    far = merged_box((0.25, 0.25, 2.0), (0.75, 0.75, 2.5))
    close = merged_box((0.0, 0.0, 1.125), (1.0, 1.0, 2.125))
    sheet = merged_box((-2.0, -2.0, 1.125), (3.0, 3.0, 2.125))
    opts = (; nlev = 0, n_quad = 3, tol = 1e-4)
    top(mesh) = [p for p in mesh.interface.panels if p.normal == (0.0, 0.0, 1.0) && p.anchor[3] == 1.0]
    signature(ps) = [(p.anchor, p.o, p.Lu, p.Lv) for p in ps]
    alone = merged_dielectric_box3d_gcq([a], [2.6]; opts...)
    remote = merged_dielectric_box3d_gcq([a, far], [2.6, 3.9]; opts...)
    @test signature(top(alone)) == signature(top(remote))
    # The smooth interior of the nearby sheet does not set the panel size.
    screened = merged_dielectric_box3d_gcq([a, sheet], [2.6, 3.9]; opts...)
    @test signature(top(alone)) == signature(top(screened))

    # A same-material filler seam must also leave the plane unchanged.
    seam = [merged_box((0.0, 0.0, 0.0), (1.0, 0.25, 1.0)), merged_box((0.0, 0.25, 0.0), (1.0, 1.0, 1.0))]
    split = merged_dielectric_box3d_gcq(seam, [2.6, 2.6]; opts...)
    @test signature(top(alone)) == signature(top(split))
    @test source_permittivity(split, (0.3, 0.25, 0.5)) == 2.6

    for grade in (1.0, 2.0)
        m = merged_dielectric_box3d_gcq([a, close], [2.6, 3.9]; opts..., grade)
        @test length(top(m)) > length(top(alone))
        # A panel reaching x = 0 sees the upper cube's lower edge across the gap.
        at_edge(p) = min((p.anchor .+ p.o)[1], (p.anchor .+ p.o .+ p.Lu .* p.eu .+ p.Lv .* p.ev)[1]) == 0.0
        near_edge = filter(at_edge, top(m))
        @test !isempty(near_edge)
        @test all(p -> abs(p.eu[1]) * p.Lu + abs(p.ev[1]) * p.Lv <= 0.125 * grade, near_edge)
        @test all(p -> !DielectricBIE.is_gl_panel(p) || DielectricBIE.panel_aspect(p) <= 4.0, top(m))
    end
end

@testset "merged_graded_along_junctions" begin
    # An interior sidewall strip, with the ends of the layer lines well beyond the panel.
    feature(lo, hi) = DielectricBIE._MergedFeature(lo, hi)
    line(z) = feature((0.0, -1.0, z), (0.0, 1.0, z))
    gl = gl_tensor_rule(3)
    function strip(features; grade = 1.0, swap = false)
        panels = TensorPanel{Float64}[]
        o, u, v = (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
        Lu, Lv = 0.125, 0.0625
        swap && ((u, v, Lu, Lv) = (v, u, Lv, Lu))
        DielectricBIE._merged_refine!(panels, (-1.0, 0.0, 0.0), o, u, v, o, Lu, Lv,
                                      nothing, nothing, gl, 1, features, grade, 16eps())
        return panels
    end
    # The 40 nm gap to the third layer line limits the cross-strip side only.
    lines = [line(0.0), line(0.0625), line(0.1025)]
    @test length(strip(lines; grade = Inf)) == 1
    for swap in (false, true)
        ps = strip(lines; swap)
        @test length(ps) == 2
        @test all(p -> (swap ? p.Lv : p.Lu) == 0.125, ps)
        @test all(p -> (swap ? p.Lu : p.Lv) == 0.03125, ps)
    end
    # A line ending opposite the strip, and the same junction endpoint alone, limit both sides.
    tip = (0.04, 0.0625, 0.03125)
    for f in (feature(tip, (1.0, tip[2], tip[3])), feature(tip, tip))
        @test all(p -> max(p.Lu, p.Lv) <= 0.0625, strip([f]))
    end
end

@testset "merged_fewer_panels" begin
    boxes, epses = merged_layout(:dense)
    opts = (; nlev = 2, n_quad = 2, tol = 1e-4)
    grid = multi_dielectric_box3d_gcq(boxes, epses; opts...)
    merged = merged_dielectric_box3d_gcq(boxes, epses; opts...)
    @test 3 * length(merged.interface.panels) < length(grid.interface.panels)
end

@testset "merged_elastance_one_wire" begin
    boxes = [merged_box((-0.5, -0.5, 0.0), (0.5, 0.5, 0.35)),
             merged_box((-0.5, -0.5, 0.35), (0.5, 0.5, 0.75)),
             merged_box((-0.5, -0.22, 0.75), (0.5, 0.22, 1.15))]
    seconds = @elapsed merged_elastance_comparison(boxes, [Inf, 3.8, Inf]; orders = (2, 4), nlev = 0,
                                                   qmax = 3.0, quad_tol = 1e-5, η_gcq = 0.3,
                                                   gcq_far = :direction, reuse = false)
    @info "One-wire elastance time" seconds
end

# Run the layout-sized operators explicitly on a host provisioned for their near builds.
if get(ENV, "BI_RUN_LAYOUT_TESTS", "0") == "1"
    @testset "merged_near_memory" begin
        project = dirname(Base.active_project())
        peaks = map(("grid", "merged")) do method
            cmd = `$(Base.julia_cmd()) --project=$project -t $(Threads.nthreads()) $(@__FILE__) near dense $method`
            parse(UInt, strip(read(cmd, String)))
        end
        @test peaks[2] < peaks[1]
    end

    @testset "merged_matches_grid" begin
        for kind in (:three, :crossing)
            @testset "$kind" begin
                boxes, epses = merged_layout(kind)
                matrices = merged_elastance_comparison(boxes, epses; quad_tol = 1e-6, η_gcq = 0.35,
                                                       gcq_far = :direction, reuse = false)
                @info "Layout elastance matrices" kind matrices
            end
        end
    end
end
