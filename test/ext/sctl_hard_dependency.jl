# SCTL.jl is a dependency of the package (no longer an extension): `using DielectricBIE` alone gives SCTL's far field
# and every backend that calls SCTL.
using DielectricBIE
using Test

@testset "sctl_hard_dependency: SCTL is a dependency, loaded with the package" begin
    # in a new process, `using DielectricBIE` without `using SCTL`: the default far field is SCTL's, and a GCQ box
    # operator with GL×GL panels (GCQNearQuad()) and a GCQPotential() build both run. Exit codes name the failing step;
    # the child's stderr is shown when it fails
    code = """
        using DielectricBIE
        isdefined(Main, :SCTL) && exit(2)                      # (SCTL is not brought into Main)
        default_far_field() isa SCTLFarField || exit(3)
        itf = single_dielectric_box3d_gcq(1.0, 1.0, 1.0, 4.0, 1.0; nlev = 1, n_quad = 4,
                                          rule = edge_gcq_rule(4.0, 1.0; tol = 1e-4))
        any(is_gl_panel, itf.panels) && any(!is_gl_panel, itf.panels) || exit(4)
        x = ones(DielectricBIE.num_points(itf))
        y = dielectric_operator(itf; near = GCQNearQuad()) * x
        all(isfinite, y) || exit(5)
        u = potential_operator(GCQPotential(), itf, [2.0 0.3 0.5; 0.1 0.2 0.5; 0.0 0.1 0.5]) * x
        all(isfinite, u) && length(u) == 3 || exit(6)
        """
    err = IOBuffer()
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -t 1 -e $code`
    p = run(pipeline(ignorestatus(cmd); stdout = devnull, stderr = err))
    p.exitcode == 0 || println("sctl_hard_dependency: the child exited with ", p.exitcode, ":\n", String(take!(err)))
    @test p.exitcode == 0
end
