```@meta
CurrentModule = DielectricBIE
```

# Polyhedra

This page covers the solver of

> X. Gao, J. Kaye, A. Barnett, *A boundary integral electrostatics solver for polyhedral domains using generalized
> Chebyshev edge quadratures*, [arXiv:2612.32916](https://arxiv.org/abs/2612.32916) (2026)

for bodies with flat faces: dielectrics, perfect conductors, and several materials meeting along shared faces and
edges. Axis-aligned boxes have meshers of their own, described in the [User guide](guide.md#Boxes-with-GCQ-edge-panels).

## Method

The surface density is singular at every edge, σ ~ Σₖ cₖ s^{αₖ} in the distance s to the edge. The solver resolves
this in the quadrature, so that the mesh is refined toward the corners only.

| Step | In the paper | In the package |
| --- | --- | --- |
| Density powers αₖ of each edge, from its sector angles and permittivities | Sec. 2 | [`CurvedGeometry`](@ref), [`junction_powers`](@ref) |
| Generalized Chebyshev quadrature (GCQ) and interpolant for those powers | Sec. 3, Alg. 1 | [`edge_gcq_rule`](@ref) |
| Quadrilateral panels, graded toward the corners | Sec. 4.1 | [`polyhedron_mesh`](@ref) |
| Far field by FMM, near field by adaptive integration of the density interpolant | Sec. 4.2 | [`dielectric_operator`](@ref) with [`SCTLFarField`](@ref) and [`GCQNearQuad`](@ref) |
| GMRES with diagonal preconditioner and L² scaling, optional total-charge constraint | Sec. 4.3, 5.1 | [`solve_dielectric_box3d_gcq`](@ref) |
| Single-layer potential on and off the surface | App. B | [`GCQPotential`](@ref), [`potential_operator`](@ref) |

A panel carries Gauss–Legendre (GL) rules in both directions, a GCQ rule across an edge it touches and GL along it, or
GCQ in both directions at a corner.

The paper's parameters correspond to these keywords of `polyhedron_mesh`:

| Paper | Keyword | Value in the paper |
| --- | --- | --- |
| GL order p | `n_quad` | 12 |
| GCQ cut-off Q, the largest exponent of the family | `qmax` | 12 |
| GCQ tolerance τ | `tol` | 1e-12 |
| corner panel size h_min = 2^(-nlev) h₀ | `nlev` | up to 12 |
| GCQ × GCQ corner panels | `corner = :gcq` | always |

`qmax = nothing`, the default, trains the rules on a larger family. It gives a few more nodes per edge panel. `corner`
defaults to `:gl`, so pass `corner = :gcq` for the paper's scheme. `corner = :vertex` is an addition to the paper, see
[Corner quadrature](#Corner-quadrature).

## A body from a triangle mesh

[`read_obj`](@ref) reads the triangles of an OBJ file, [`orient_outward`](@ref) checks that they form a closed surface
and orients them, and [`polyhedron_patches`](@ref) splits each into three quadrilaterals, one per corner. Every side of
a triangle must be an edge of the body: triangles that lie in one plane and share a side are not supported, so give
faces with more than three corners as polygons, as in the next section.

```julia
using DielectricBIE

V, F = read_obj("model.obj")
F, volume = orient_outward(V, F)
patches, quads = polyhedron_patches(V, F; eps_in = 2.0)          # ε = 2 inside, 1 outside
interface, rules, powers = polyhedron_mesh(CurvedGeometry(patches), quads;
                                           nlev = 4, n_quad = 12, qmax = 12, tol = 1e-12, corner = :gcq)

A = dielectric_operator(interface; far = SCTLFarField(tol = 1e-12))
b = rhs_dielectric_box3d(interface, PointSource((0.1, 0.2, 0.15), 1.0), 2.0)
σ, stats = solve_dielectric_box3d_gcq(A, b, interface; rtol = 1e-12)

targets = [0.0 0.1; 0.0 0.0; 3.0 4.0]                            # 3 × m
u = potential_operator(GCQPotential(far = :direct, scope = :none), interface, targets) * σ
```

`u` is the potential induced by the surface charge. OBJ files often store irrational coordinates to six digits;
`read_obj(file; snap = [x₁, x₂])` replaces coordinates within 1e-5 of ±x₁, ±x₂ by the exact values.

## Polygonal faces and several materials

The mesher takes any list of quadrilateral patches whose sides at U = 0 and V = 0 lie on edges. A convex polygonal face
gives one per corner: the corner, the midpoints of its two edges, and the centroid. Split a nonconvex face into convex
pieces.

```julia
import DielectricBIE as DB

# The columns of P are the vertices of the face, ordered so that the right-hand normal points from eps_in to eps_out.
function face_patches(P, eps_in, eps_out)
    m = size(P, 2); g = vec(sum(P, dims = 2)) ./ m
    quads = map(1:m) do a
        c = P[:, a]; A = (P[:, mod1(a + 1, m)] .- c) ./ 2; B = (P[:, mod1(a - 1, m)] .- c) ./ 2
        DB.BilinearQuad(Tuple(c), Tuple(A), Tuple(B), Tuple(g .- c .- A .- B))
    end
    return [SurfacePatch(q; eps_in, eps_out) for q in quads], quads
end
```

Concatenate the patches and the quadrilaterals of all faces. A face shared by two bodies is meshed once, with the
permittivities of its two sides. `CurvedGeometry` finds which patches meet at each edge and gives every edge the rule of
its own junction, whatever the number of materials.

## Corner quadrature

Near a vertex the density contains terms of the form ``r^{γ-1} Φ(ω)``. A diagonal cut from the
vertex divides the corner square into two flat triangles. On each one the Duffy map
``y(ρ,t) = c + ρ(e + t d)`` follows rays from the vertex ``c``. The angular rule resolves the
edge at ``t = 0``, and ``t = 1`` lies on the diagonal. The radial GCQ rule integrates the
density powers ``γ-1`` and their smooth factors. The panel Jacobian supplies the factor ``ρ``.

```julia
interface, rules, powers = polyhedron_mesh(CurvedGeometry(patches), quads; corner = :vertex,
                                           nlev = 1, n_quad = 12, tol = 1e-12)
```

With `vertex_powers = nothing`, the mesher intersects the tangent cone with the unit sphere.
Each incident face gives a great-circle arc with its own interface contrast. Arcs merge
only across smooth seams. This includes reentrant faces that span more than half a circle.
Coplanar faces with different contrasts stay separate. Internal interfaces and bodies
touching only at the vertex contribute to the same network of arcs.
[`curved_gcq_mesh`](@ref) uses the same pencil and radial rules. A collapsed side
can also contribute a curved arc, as described in [Curved surfaces](@ref).

The mesher finds non-integer potential exponents ``0 < γ < 7`` by a Beyn contour search
on a coarse one-dimensional Mellin pencil, then refines them on a finer grid by real
secant iteration. Congruent networks with matching contrasts share a calculation within
the mesh, including reflected copies. The returned `rules` and `powers` still describe the edges.

To override the automatic calculation, supply
`vertex_powers = c -> density_powers[c]`, where `density_powers` maps each vertex coordinate
(a tuple of three `Float64`s) to a vector of **density** powers. Subtract one from potential
exponents before passing them in. For example, the leading density power of a conducting
cube is `0.454173734301360 - 1`.

The default `vertex_floor = 1e-6` keeps radial nodes at least that fraction of the way along
each ray. This limits roundoff in absolute coordinates when a point is close to both the
vertex and an edge. The separate `floor` keyword controls edge nodes. Both floors restrict
the choice of nodes while integrating over the entire panel.

With `n_quad = 12`, `tol = 1e-12` and a direct far field, this gives the capacitance of the unit cube to 3e-15 at `nlev = 1`
(54,528 unknowns), where `corner = :gcq` has an error of 1.2e-10.

## Perfect conductors and capacitance

Pass `eps_in = Inf`. In the notation of the paper, the density then solves (½ + Dᵀ)σ = 0 with a prescribed total charge, which
`constraints = [(nodes, charge)]` imposes. The capacitance follows from the electrostatic energy,
C = q² / (4π ∫ σ Sσ) with q = ∫ σ, in units of 4πε₀:

```julia
using LinearAlgebra

N = DB.num_points(interface); w = DB.all_weights(interface)
A = dielectric_operator(interface; far = SCTLFarField(tol = 1e-12))
σ, stats = solve_dielectric_box3d_gcq(A, zeros(N), interface; rtol = 1e-13, constraints = [(1:N, 1.0)])

X, _ = DB._node_coords(interface)
u = potential_operator(GCQPotential(far = :direct, reuse = true), interface, X) * σ    # Sσ at the nodes
q = dot(w, σ)
C = q^2 / (4π * dot(w .* σ, u))
```

Use the computed charge q in the formula. On a coarse mesh it differs from the prescribed one by the discretization
error, and assuming it is exact loses the fast convergence of the energy. The error of this C decays as
h_min^(3 + 2α_c), with α_c the leading density power at the worst corner. The estimate q / (4πu) from the potential at an
interior point decays as h_min^(2 + α_c) only.

The node sum of the energy uses `far = :direct`, which costs O(N²). For large N, `far = SCTLFarField(tol = 1e-12)` is
faster, and its error enters C directly.

## Reproducing the paper

[`examples/polyhedra_paper.jl`](https://github.com/xuanzhaogao/DielectricBIE.jl/blob/main/examples/polyhedra_paper.jl)
computes the capacitance of the unit cube (Table 1) and the polarizability of two tetrahedra that share a face
(Table 3):

```sh
OMP_NUM_THREADS=16 julia --project=<env> -t 16 examples/polyhedra_paper.jl cube 4
OMP_NUM_THREADS=16 julia --project=<env> -t 16 examples/polyhedra_paper.jl tetrahedra 4
```

The last argument is `nlev`; the rows of the tables are `nlev` = 4, 8 and 12. The paper reports, on one node with 96
cores:

| Problem | nlev | Unknowns | GMRES iterations | Relative error | Setup + solve (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cube, C = 0.66067815409956799916 | 4 | 72,792 | 27 | 3.7e-13 | 6.6 |
| | 8 | 135,000 | 28 | 4.1e-15 | 12.1 |
| | 12 | 197,208 | 29 | 2.2e-15 | 18.4 |
| Two tetrahedra (ε = 10, 2), α_zz = 2.5551264571 | 4 | 68,724 | 38 | 1.9e-10 | 12.7 |
| | 8 | 126,612 | 38 | 2.0e-12 | 24.9 |
| | 12 | 184,500 | 39 | 4.2e-14 | 40.7 |

The errors of the tetrahedra are against a finer solution with more digits than the value printed here.

For screened electron repulsion integrals (Sec. 5.3), see [Lattice campaigns](campaign.md).

## Accuracy

- **Corners set the error** with `corner = :gl` and `:gcq`. Edges need no refinement. Raise `nlev` until the corner error is
  below the target, or use `corner = :vertex` with `nlev` = 1 or 2.
- **Then the GL order.** For the cube's capacitance, the error levels off near 3e-12, 3e-14 and 3e-15 at `n_quad` = 8, 10
  and 12.
- **FMM tolerance.** With PVFMM at `tol = 1e-12`, the potentials in the polarizability tests of the paper level off near
  1e-12.
- **Near field.** [`dielectric_operator`](@ref) picks the quadrature for flat panels automatically. The rows integrate
  the panel's density interpolant to rounding error, and congruent pairs of panels share their rows. Separations are
  computed from panel parameters, so they stay accurate for nodes as close as 1e-7 panel sizes to an edge.

[`edge_gcq_rule`](@ref) documents the further options `ninterp`, `grid_tol`, `density_tol` and `floor`, which
`polyhedron_mesh` passes on. The defaults suit all the examples above.

## Limitations

- The automatic vertex search uses double precision and covers ``0 < γ < 7``. It can miss nearly
  coincident exponents or exponents very close to integer poles. Use `vertex_powers` to supply known powers.
- Two sides of a panel that both lie on edges must be adjacent, which the splitting into one quadrilateral per corner
  ensures.
