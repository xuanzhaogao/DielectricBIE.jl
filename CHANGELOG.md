# Changelog

## Unreleased

### Added

- `CurvedGeometry` records vertices and collapsed patch sides. `curved_gcq_mesh` computes
  radial density powers from the tangent cone by default, including smooth closed links,
  mixed curved and flat faces, and multiple materials. The search covers noninteger
  potential exponents `0 < γ < 7`. Use `vertex_powers` to supply density powers directly.
  Curved near quadrature accepts weighted GCQ rules in both coordinates.
- `polyhedron_mesh(...; corner = :vertex)`: corner panels split into two triangles with a radial GCQ rule for the
  density powers of the vertex. The automatic Mellin search handles multiple materials, internal
  interfaces and bodies touching at a vertex. It refines coarse contour estimates with real solves
  and reuses exponents across congruent vertices. Use `vertex_powers` to override it.
- Complex permittivity for lossy dielectrics, with oscillatory edge rules for two-sector wedges
  (`polyhedron_mesh` with `edge_powers`), `complex_dielectric_operator` and `solve_complex_dielectric`.

## 0.2.0

This version contains the solver of [arXiv:2612.32916](https://arxiv.org/abs/2612.32916), *A boundary integral
electrostatics solver for polyhedral domains using generalized Chebyshev edge quadratures*.

### Added

- Generalized Chebyshev quadrature (GCQ) rules for edge singularities: `junction_powers`, `edge_density_powers`,
  `edge_gcq_rule` and `universal_gcq_rule`.
- GCQ meshes for polyhedra (`polyhedron_mesh`, with the family cut-off `qmax`), for one or several boxes, including
  boxes that share faces (`single_dielectric_box3d_gcq`, `multi_dielectric_box3d_gcq`, `merged_dielectric_box3d_gcq`),
  and for curved patches (`curved_gcq_mesh`).
- Perfect conductors (`eps_in = Inf`) and total-charge constraints (`solve_dielectric_boxes_gcq`,
  `box_charge_constraints`), and the capacitance of a box (`box_capacitance_gcq`).
- One interface for operators and potentials: `dielectric_operator` and `potential_operator`, with `SCTLFarField`,
  `GCQNearQuad` and `GCQPotential`.
- Block GMRES with charge constraints and a two-level preconditioner
  (`solve_dielectric_box3d_gcq_block_constrained`, `build_dielectric_box3d_gcq_preconditioner`).
- A GCQ mode for four-index campaigns (`gcq_four_index`, `run_gcq_campaign`).
- An example that reproduces the cube capacitance and two-tetrahedra polarizability of the paper
  (`examples/polyhedra_paper.jl`).

### Changed (breaking)

- SCTL.jl is a required dependency and supplies the FMM. It is not registered yet; see the installation notes.
- The Gauss–Legendre box meshers return `TensorPanel`s in place of `FlatPanel`s.
- Batch files written by version 0.1 cannot be read. Rerun the solve phase of a campaign.

### Removed (breaking)

- The 2D solvers, kernels and plots.
- The FMM2D and FMM3D backends and the HCubature near-field quadrature.

The section "Removed APIs" of the user guide gives the replacements.
