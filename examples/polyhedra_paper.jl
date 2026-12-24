# The two kinds of polyhedral benchmark in Sections 5.1 and 5.2 of
#   X. Gao, J. Kaye, A. Barnett, "A boundary integral electrostatics solver for polyhedral domains using generalized
#   Chebyshev edge quadratures", arXiv:2612.32916 (2026):
#   1. the capacitance of the perfectly conducting unit cube (Table 1);
#   2. the polarizability of two tetrahedra (ε = 10 and 2) that share a face, in the field E = ẑ (Table 3).
# Both use the paper's parameters: GL order p = 12, GCQ cut-off Q = 12, rule and FMM tolerances 1e-12, GMRES 1e-13.
#
#   OMP_NUM_THREADS=16 julia --project=<env> -t 16 examples/polyhedra_paper.jl [cube|tetrahedra] [nlev]
#
# <env> holds DielectricBIE and SCTL (see the README). `nlev` is the number of dyadic levels toward every corner
# (default 4, the first row of each table; the tables' other rows are nlev = 8 and 12).

using DielectricBIE, LinearAlgebra, Printf
import DielectricBIE as DB
BLAS.set_num_threads(1)               # Julia's threads and SCTL's OpenMP threads do the work

# Quadrilaterals of a convex polygonal face, one per corner: the corner, the midpoints of its two edges and the
# centroid. The columns of P are the vertices, ordered so that the right-hand normal points from eps_in to eps_out.
function face_patches(P, eps_in, eps_out)
    m = size(P, 2); g = vec(sum(P, dims = 2)) ./ m
    quads = map(1:m) do a
        c = P[:, a]; A = (P[:, mod1(a + 1, m)] .- c) ./ 2; B = (P[:, mod1(a - 1, m)] .- c) ./ 2
        DB.BilinearQuad(Tuple(c), Tuple(A), Tuple(B), Tuple(g .- c .- A .- B))
    end
    return [SurfacePatch(q; eps_in, eps_out) for q in quads], quads
end
join_faces(faces) = reduce(vcat, first.(faces)), reduce(vcat, last.(faces))

mesh(patches, quads, nlev) =
    polyhedron_mesh(CurvedGeometry(patches), quads; nlev, n_quad = 12, qmax = 12, tol = 1e-12, corner = :gcq)[1]

# C / (4πε₀) = q² / (4π ∫σ Sσ) of the conducting unit cube, from the electrostatic energy. The solve prescribes the total
# charge 1, which the discrete density meets only to its own accuracy: the formula takes q = ∫σ.
function cube_capacitance(nlev)
    faces = map(Iterators.product(1:3, (-1, 1))) do (d, s)
        e = Matrix(0.5I, 3, 3); a, b = e[:, mod1(d + 1, 3)], e[:, mod1(d + 2, 3)]; n = s .* e[:, d]
        P = [n .- a .- b n .+ a .- b n .+ a .+ b n .- a .+ b]
        face_patches(s > 0 ? P : P[:, [1, 4, 3, 2]], Inf, 1.0)
    end
    itf = mesh(join_faces(vec(faces))..., nlev)
    N = DB.num_points(itf); w = DB.all_weights(itf)
    A = dielectric_operator(itf; far = SCTLFarField(tol = 1e-12))
    σ, stats = solve_dielectric_box3d_gcq(A, zeros(N), itf; rtol = 1e-13, constraints = [(1:N, 1.0)])
    X, _ = DB._node_coords(itf)
    u = potential_operator(GCQPotential(far = :direct, reuse = true), itf, X) * σ
    q = dot(w, σ)
    return (; N, iterations = stats.niter, value = q^2 / (4π * dot(w .* σ, u)))
end

# α_zz = ∫ z σ of two regular tetrahedra of edge √3 sharing a face in z = 0, ε = 10 above and 2 below, for E = ẑ.
function tetrahedra_polarizability(nlev)
    base = [1.0 -0.5 -0.5; 0.0 sqrt(3) / 2 -sqrt(3) / 2; 0.0 0.0 0.0]          # counter-clockwise seen from +z
    top, bottom = [0.0, 0.0, sqrt(2)], [0.0, 0.0, -sqrt(2)]
    faces = [face_patches(base, 2.0, 10.0)]                                     # the shared face, once
    for (i, j) in ((1, 2), (2, 3), (3, 1))
        push!(faces, face_patches([base[:, i] base[:, j] top], 10.0, 1.0))
        push!(faces, face_patches([base[:, j] base[:, i] bottom], 2.0, 1.0))
    end
    itf = mesh(join_faces(faces)..., nlev)
    X, normals = DB._interface_targets_normals(itf); w = DB.all_weights(itf)
    A = dielectric_operator(itf; far = SCTLFarField(tol = 1e-12))
    σ, stats = solve_dielectric_box3d_gcq(A, -normals[3, :], itf; rtol = 1e-13)  # b = n·∇u_ext, u_ext = -z
    return (; N = DB.num_points(itf), iterations = stats.niter, value = dot(w .* X[3, :], σ))
end

function main(args)
    which = isempty(args) ? "all" : args[1]; nlev = length(args) < 2 ? 4 : parse(Int, args[2])
    for (name, f, ref) in (("cube", cube_capacitance, 0.66067815409956799916), ("tetrahedra", tetrahedra_polarizability, 2.5551264571))
        which in (name, "all") || continue
        t = @elapsed r = f(nlev)
        @printf("%-10s nlev %2d  N %7d  GMRES %d  value %.16f  relative difference from the reference %.1e  (%.0f s)\n",
                name, nlev, r.N, r.iterations, r.value, abs(r.value / ref - 1), t)
    end
end
abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS)
