using SHA
import DielectricBIE as BI

function box_mesh_cases(f)
    dims = (1.0, 1.0, 1.0)
    ps = BI.PointSource((0.15, -0.12, 0.08), 1.0)
    rhs(p, n) = -ps.charge * BI.laplace3d_grad(ps.point, p, n) / 2.0
    vs = BI.VolumeSource([(4.5, 4.5, 4.5), (5.0, 5.0, 5.0)], [1.0, 1.0], [1.0, 1.0])
    xs = [4.5, 5.0]
    grid_vs = BI.VolumeSource{Float64, 3}((xs, xs, xs), ones(2, 2, 2), ones(2, 2, 2))
    boxes = [(center = (0.0, 0.0, 0.0), Lx = 2.0, Ly = 2.0, Lz = 2.0),
             (center = (1.5, 0.0, 0.0), Lx = 1.0, Ly = 1.0, Lz = 1.0)]
    es = [2.0, 4.0]
    unit_box(center) = (; center, Lx = 1.0, Ly = 1.0, Lz = 1.0)
    touching = unit_box.([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)])
    f("single_unit", BI.single_dielectric_box3d(dims..., 4, 0.3, 2.0, 1.0))
    f("single_outer_rhs", BI.single_dielectric_box3d(8.0, 8.0, 8.0, 3, 1.0, 4.0, 1.0))
    f("single", BI.single_dielectric_box3d(1.0, 2.0, 3.0, 4, 0.3, 2.0, 1.0))
    f("single_rhs", BI.single_dielectric_box3d_rhs_adaptive(dims..., 4, rhs, 0.3, 1e-4, 2.0, 1.0; max_depth = 4))
    f("single_point", BI.single_dielectric_box3d_rhs_adaptive(dims..., 4, ps, 2.0, 0.3, 1e-4, 2.0, 1.0; max_depth = 4))
    ps_var = BI.PointSource((0.12, -0.08, 0.05), 1.0)
    rhs_var(p, n) = -ps_var.charge * BI.laplace3d_grad(ps_var.point, p, n) / 2.0
    f("single_varquad", BI.single_dielectric_box3d_rhs_adaptive_varquad(dims..., 6, rhs_var, 0.3, 1e-4, 2.0, 1.0; max_depth = 4))
    f("single_varquad_point", BI.single_dielectric_box3d_rhs_adaptive_varquad(dims..., 6, ps, 2.0, 0.3, 1e-4, 2.0, 1.0; max_depth = 4))
    f("single_volume", BI.single_dielectric_box3d_rhs_adaptive(dims..., 4, grid_vs, 1.0, 0.3, 1e-4, 2.0, 1.0; max_depth = 4))
    f("single_field", BI.single_dielectric_box3d_rhs_adaptive(dims..., 4, BI.PrecomputedVolumeField(grid_vs; tol = 1e-6),
                                                              1.0, 0.3, 1e-4, 2.0, 1.0; max_depth = 4))
    near_vs = BI.GaussianVolumeSource((0.0, 0.0, 0.45), 0.05, 8, 1e-6)
    f("single_near_volume", BI.single_dielectric_box3d_rhs_adaptive(dims..., 4, near_vs, 2.0, 0.3, 1e-4, 4.0, 1.0;
                                                                   max_depth = 3))
    common_vs = BI.GaussianVolumeSource((0.0, 0.0, 0.0), 0.3, 12, 1e-6)
    common_field = BI.PrecomputedVolumeField(common_vs; tol = 1e-4, compute_pot = false)
    f("single_volume_field_pair_volume", BI.single_dielectric_box3d_rhs_adaptive(4.0, 4.0, 1.0, 4, common_vs,
                                                               1.0, 0.26, 1e-3, 3.0, 1.0; max_depth = 8))
    f("single_volume_field_pair_field", BI.single_dielectric_box3d_rhs_adaptive(4.0, 4.0, 1.0, 4, common_field,
                                                               1.0, 0.26, 1e-3, 3.0, 1.0; max_depth = 8))
    f("multi_one", BI.multi_dielectric_box3d(4, 0.3, touching[1:1], es[1:1]))
    f("multi_touching", BI.multi_dielectric_box3d(4, 0.3, touching, es))
    f("multi_l_shape", BI.multi_dielectric_box3d(4, 0.3, [touching; unit_box((0.0, 1.0, 0.0))], [2.0, 3.0, 4.0]))
    f("multi", BI.multi_dielectric_box3d(4, 0.3, boxes, es))
    ps_multi = BI.PointSource((0.1, 0.1, 0.1), 1.0)
    rhs_multi(p, n) = -ps_multi.charge * BI.laplace3d_grad(ps_multi.point, p, n) / 2.0
    f("multi_point", BI.multi_dielectric_box3d_rhs_adaptive(4, 0.3, boxes, es, ps_multi, 2.0, 1e-4; max_depth = 4))
    f("multi_rhs", BI.multi_dielectric_box3d_rhs_adaptive(4, 0.3, touching, es, rhs_multi, 1e-4; max_depth = 4))
    f("multi_volume", BI.multi_dielectric_box3d_rhs_adaptive(4, 0.3, boxes, es, grid_vs, 1e-4; max_depth = 4))
    f("multi_sources", BI.multi_dielectric_box3d_rhs_adaptive(4, 0.3, boxes, es, [grid_vs, vs], [1.0, 1.0],
                                                             1e-4; max_depth = 4))
end

# Hash the raw floating-point bit patterns in panel order, including panel boundaries and grading flags.
function box_mesh_digest(itf)
    io = IOBuffer()
    for (i, p) in enumerate(itf.panels)
        write(io, Int64(length(p.points)), p.is_edge, itf.eps_in[i], itf.eps_out[i])
        write(io, p.normal...)
        for y in p.points
            write(io, y...)
        end
        write(io, p.weights)
    end
    return bytes2hex(sha256(take!(io)))
end
