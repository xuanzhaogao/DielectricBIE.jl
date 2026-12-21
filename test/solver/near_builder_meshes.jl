# The meshes of the builder's tests (product_near_build.jl) and the hash of its builds, which the determinism test
# also computes in fresh processes on other thread counts (included there on its own).
using DielectricBIE, SparseArrays, LinearAlgebra, CRC32c
import DielectricBIE as DB

# two boxes of different sizes, touching (a shared face meshed once), offset: no symmetry between them; GL×GL, edge
# and corner panels, and nodes of a GCQ rule near every edge
function pnb_boxes(; nlev = 0, n_quad = 3, tol = 1e-3, box_mesher = multi_dielectric_box3d_gcq)
    # Keep the full sparse references small. The merged grading tests exercise proximity refinement.
    kw = box_mesher === merged_dielectric_box3d_gcq ? (; grade = Inf) : (;)
    boxes = [(center = (0.0, 0.0, 0.0), Lx = 1.0, Ly = 1.0, Lz = 1.0),
             (center = (0.95, 0.13, 0.07), Lx = 0.9, Ly = 0.8, Lz = 0.75)]
    return box_mesher(boxes, [4.0, 2.0], 1.0; nlev, n_quad, tol, kw...).interface
end

# the regular octahedron's polyhedron mesh (tilted faces, _BilinearMap panels)
function pnb_octahedron(; nlev = 1, n_quad = 5, tol = 1e-6)
    V = [1.0 -1.0 0.0 0.0 0.0 0.0; 0.0 0.0 1.0 -1.0 0.0 0.0; 0.0 0.0 0.0 0.0 1.0 -1.0]
    F0 = reduce(hcat, [(i == 1 ? 1 : -1) * (j == 3 ? 1 : -1) * (k == 5 ? 1 : -1) > 0 ? [i, j, k] : [i, k, j]
                       for i in (1, 2), j in (3, 4), k in (5, 6)])
    patches, quads = polyhedron_patches(V, orient_outward(V, F0)[1]; eps_in = 2.0)
    itf, _, _ = polyhedron_mesh(CurvedGeometry(patches), quads; nlev, n_quad, tol, corner = :gcq)
    return itf
end

# the builder's blocks with no node rule subtracted (the policy skips every pair: rcut = Inf): the exact rows
pnb_rows(itf, kernel, q; sources = eachindex(itf.panels)) =
    (X = DB._node_coords(itf); DB._near_panel_blocks(itf, kernel, X[1], kernel == :dt ? X[2] : nothing, DB._node_owners(itf);
                                                     sources, q, policy = DB._NodeRulePolicy(Inf)))

# CRC32c of the arrays of the box Dᵀ build (every panel by the traversal, reuse on) and the octahedron's planar Dᵀ
# and single layer (reuse on), as the public CSC and as the operator's BlockCorrection
function pnb_hash_builds()
    h(c, a) = crc32c(reinterpret(UInt8, vec(a)), c)
    c = UInt32(0)
    # the meshes at one BLAS thread: polyhedron_mesh's weights depend on OpenBLAS's thread count (the octahedron's
    # differ bit-wise between 8 and 1 threads), and the test is of the builder
    box, oct = DB._blas_single(() -> (pnb_boxes(), pnb_octahedron()))
    for (itf, q, ks) in ((box, GCQNearQuad(), (:dt,)), (oct, PlanarProductNearQuad(), (:dt, :slp)))
        for k in ks
            C = k == :dt ? near_corrections(q, itf) : planar_slp_corrections(itf; q)
            c = h(h(h(c, C.colptr), C.rowval), C.nzval)
            B = if q isa GCQNearQuad
                F, Bq = DB._dt_parts(SCTLFarField(tol = 1e-12), q, itf)
                close(F.fmm)
                Bq
            else
                DB._pn_corrections(q, itf, k; blocks = true)
            end
            for M in B.blocks
                c = h(c, M)
            end
            for r in B.rows
                c = h(c, r)
            end
        end
    end
    return c
end
