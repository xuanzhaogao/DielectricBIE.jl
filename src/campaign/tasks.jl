# src/campaign/tasks.jl
# Campaign phase functions: prepare, solve_batch, eval_batch, assemble_v,
# pending_batches — plus *_core variants for in-memory reuse and four_index_integrals.
# Adapted from CampaignLib/tasks.jl; uses CampaignInput from toml_input.jl.

using Sockets

# ---------------------------------------------------------------------------
# Params fingerprint (no nx/ny; hashes explicit orbital list)
# ---------------------------------------------------------------------------

_params_string(c::CampaignInput) =
    "norb=$(length(c.orbitals)) cutoff=$(c.neighbor_cutoff) n_per_batch=$(c.n_centers_per_batch) k_target=$(c.k_target) overrides=$(c.pair_overrides)"

# Manifest derivation shared by `prepare` (file-based) and `four_index_integrals`
# (in-memory): centers, neighbor pairs (or explicit overrides), and batches.
function _centers_pairs_batches(c::CampaignInput)
    centers = enumerate_centers(c)
    pairs   = c.pair_overrides === nothing ?
        enumerate_pairs(centers, c.neighbor_cutoff) : c.pair_overrides
    batches = c.k_target === nothing ?
        build_batches(pairs, c.n_centers_per_batch) :
        build_batches(pairs, centers, c.k_target)
    return centers, pairs, batches
end

# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------

"""
    prepare(c::CampaignInput) -> Vector{BatchSpec}

Phase 1 (one process, threaded): everything that does not depend on a solve.

1. Enumerate centers, pairs and batches; write `centers.tsv` + `manifest.tsv`.
2. Assemble every batch's pair densities, `Threads.nthreads()` batches at a time, into
   `rho/rho_<id>.jls` ([`save_rho_batch`](@ref)). `solve_batch` and `eval_batch` read them
   instead of assembling the densities again.
3. Merge the batch supports into the shared eval target set, `targets.jls`:
   `(; gidx, positions, batch_ids, rows)`, with `rows[k]` the rows of batch `batch_ids[k]`'s
   support in `gidx`.

Step 2 is the only costly one: run `prepare` with as many threads as the node has cores
(`julia -t <cores>`). Idempotent: existing outputs are kept (delete them to re-prepare), and a
killed run resumes at the batches without a density file. Guards against parameter drift via
`manifest.params`.
"""
function prepare(c::CampaignInput)
    batches = _prepare_manifest(c)
    _prepare_densities(c, batches)
    _prepare_targets(c, batches)
    return batches
end

# Step 1 of `prepare`: centers.tsv + manifest.tsv (kept if present, after the parameter check).
function _prepare_manifest(c::CampaignInput)
    params_file = joinpath(c.root, "manifest.params")
    if isfile(manifest_path(c)) && isfile(centers_path(c))
        @info "prepare: manifest exists, skipping" manifest_path(c)
        if isfile(params_file)
            stored = strip(read(params_file, String))
            current = _params_string(c)
            stored == current || error(
                "Campaign parameters changed since last prepare.\n" *
                "  stored : $stored\n" *
                "  current: $current\n" *
                "Delete the manifest files in $(c.root) to re-prepare.")
        else
            @warn "prepare: manifest.params missing (old campaign); skipping parameter check"
        end
        return read_manifest(manifest_path(c))
    end
    centers, pairs, batches = _centers_pairs_batches(c)
    mkpath(c.root)
    write_centers(centers_path(c), centers)
    write_manifest(manifest_path(c), batches)
    write(params_file, _params_string(c))
    @info "prepare: wrote manifest" n_centers=length(centers) n_pairs=length(pairs) n_batches=length(batches)
    return batches
end

# Step 2 of `prepare`: the pair densities of every batch without a complete density file, one
# batch per thread (assemble_lattice_batch only reads the shared templates).
function _prepare_densities(c::CampaignInput, batches::Vector{BatchSpec})
    todo = [b for b in batches if !is_complete_rho(rho_path(c, b.batch_id))]
    isempty(todo) && return nothing
    t0 = time()
    grids = [t[2] for t in load_templates!(c)]   # fill the (unlocked) template cache before the threads
    byid = Dict(ct.id => ct for ct in read_centers(centers_path(c)))
    srtol = c.solve["support_rtol"]
    Threads.@threads :dynamic for spec in todo
        b = assemble_lattice_batch(grids, _insts_for(byid, spec), spec.pairs; support_rtol = srtol)
        save_rho_batch(rho_path(c, spec.batch_id), spec.batch_id, b)
    end
    @info "prepare: wrote pair densities" n_batches=length(todo) nthreads=Threads.nthreads() t=time() - t0
    return nothing
end

# Step 3 of `prepare`: targets.jls from the supports in the density-file headers. A targets.jls
# without `rows` (written by the former consolidate phase) is rebuilt.
function _prepare_targets(c::CampaignInput, batches::Vector{BatchSpec})
    isfile(targets_path(c)) && haskey(open(deserialize, targets_path(c)), :rows) && return nothing
    t0 = time()
    hs = Vector{Any}(undef, length(batches))
    Threads.@threads :dynamic for k in eachindex(batches)
        hs[k] = load_rho_header(rho_path(c, batches[k].batch_id))
    end
    gidx, positions, rows = _merge_supports([h.gidx for h in hs], load_templates!(c)[1][2])
    _atomic_serialize(targets_path(c),
        (; gidx, positions, batch_ids = [b.batch_id for b in batches], rows))
    @info "prepare: wrote the target set" n_targets=length(gidx) t=time() - t0
    return nothing
end

# The shared eval target set: the sorted union of the batch supports, its Cartesian positions,
# and the rows of each support in it.
function _merge_supports(gidxs::AbstractVector, dg)
    gidx = unique!(sort!(reduce(vcat, gidxs; init = NTuple{3,Int}[])))   # sorted input: unique! is one pass
    positions = grid_positions(dg, gidx)
    rows = Vector{Vector{Int}}(undef, length(gidxs))
    Threads.@threads :dynamic for k in eachindex(gidxs)
        rows[k] = [searchsortedfirst(gidx, g) for g in gidxs[k]]
    end
    return gidx, positions, rows
end

# ---------------------------------------------------------------------------
# pair-density files (written by prepare; read by solve_batch, eval_batch, assemble_v)
# ---------------------------------------------------------------------------

const RHO_FORMAT_VERSION = 1

"""
    save_rho_batch(path, batch_id, b::LatticeBatch)

Write one batch's assembled pair densities atomically, as two serialized objects: a header
`(; version, batch_id, pair_ids, gidx, weights, tw_sum)`, with `tw_sum[k] = Σ w ρ_k`, then the
`n × K` density matrix. The target-set merge and `assemble_v` need only the header, which
[`load_rho_header`](@ref) reads without the densities.
"""
function save_rho_batch(path::AbstractString, batch_id::Int, b::LatticeBatch)
    tw_sum = [sum(b.weights .* b.densities[:, k]) for k in 1:num_pairs(b)]
    header = (; version = RHO_FORMAT_VERSION, batch_id, pair_ids = b.pair_ids, gidx = b.gidx,
              weights = b.weights, tw_sum)
    d = dirname(path)
    isempty(d) || mkpath(d)
    tmp = string(path, ".tmp.", getpid(), "_", rand(UInt32))
    open(tmp, "w") do io
        serialize(io, header)
        serialize(io, b.densities)
    end
    mv(tmp, path; force = true)
    return path
end

_rho_header_ok(h) = h isa NamedTuple && get(h, :version, 0) == RHO_FORMAT_VERSION

"""
    load_rho_header(path) -> (; version, batch_id, pair_ids, gidx, weights, tw_sum)

The header of a pair-density file, without reading its densities.
"""
function load_rho_header(path::AbstractString)
    h = open(deserialize, path)
    _rho_header_ok(h) || error("$path: not a pair-density file of format version $RHO_FORMAT_VERSION")
    return h
end

"""
    load_rho_batch(path) -> (; version, batch_id, pair_ids, gidx, weights, tw_sum, densities)

A pair-density file: its header fields plus the `n × K` densities.
"""
function load_rho_batch(path::AbstractString)
    open(path) do io
        h = deserialize(io)
        _rho_header_ok(h) || error("$path: not a pair-density file of format version $RHO_FORMAT_VERSION")
        D = deserialize(io)
        size(D) == (length(h.gidx), length(h.pair_ids)) || error("$path: densities/support mismatch")
        return merge(h, (; densities = D))
    end
end

"True iff `path` holds a pair-density file of the current version (writes are atomic)."
function is_complete_rho(path::AbstractString)
    isfile(path) || return false
    try
        load_rho_header(path)
        return true
    catch
        return false
    end
end

# The primitive sampling-cell basis of datagrid `dg` (its cell vectors over the grid counts).
function _lattice_basis(dg)
    At, Bt, Ct = true_cell_vectors(dg)
    return ((At[1] / dg.nx, At[2] / dg.nx, At[3] / dg.nx),
            (Bt[1] / dg.ny, Bt[2] / dg.ny, Bt[3] / dg.ny),
            (Ct[1] / dg.nz, Ct[2] / dg.nz, Ct[3] / dg.nz))
end

# The LatticeBatch of a pair-density file, as assemble_lattice_batch returns it (positions by
# grid_point on the first template, `dg`).
_lattice_batch(r, dg) = LatticeBatch(r.pair_ids, r.gidx, grid_positions(dg, r.gidx), r.weights,
                                     r.densities, _lattice_basis(dg))

# ---------------------------------------------------------------------------
# pending_batches
# ---------------------------------------------------------------------------

"""
    pending_batches(c::CampaignInput, phase::Symbol) -> Vector{Int}

Batch ids still to do, derived from files on disk.
`:prepare` → no complete pair-density file; `:solve` → no complete batch file;
`:eval` → no complete V file.
"""
function pending_batches(c::CampaignInput, phase::Symbol)
    isfile(manifest_path(c)) || error("manifest not found at $(manifest_path(c)); run prepare(c) first")
    batches = read_manifest(manifest_path(c))
    ids = getfield.(batches, :batch_id)
    if phase === :prepare
        return [id for id in ids if !is_complete_rho(rho_path(c, id))]
    elseif phase === :solve
        return [id for id in ids if !is_complete_batch(batch_path(c, id))]
    elseif phase === :eval
        return [id for id in ids if !_is_complete_v(v_path(c, id))]
    end
    error("unknown phase $phase")
end

# ---------------------------------------------------------------------------
# V file helpers
# ---------------------------------------------------------------------------

# v2 adds `rows`: the global pair indices this block covers. Introduced when a batch owed only
# a symmetry-restricted subset; that was measured to be a large net loss and removed, so `rows`
# is now always 1:n_pairs. The field is kept so v2 files written either way stay readable.
const V_FORMAT_VERSION = 2

function save_v_rows(path::AbstractString, batch_id::Int,
        source_pairs::Vector{Tuple{Int,Int}}, target_pairs::Vector{Tuple{Int,Int}},
        V::Matrix{Float64}, stats::Dict{String,Any}; rows::Vector{Int})
    _atomic_serialize(path, (; version = V_FORMAT_VERSION, batch_id,
        source_pairs, target_pairs, rows, V, stats))
end

function load_v_rows(path::AbstractString)
    vr = open(deserialize, path)
    vr.version == V_FORMAT_VERSION ||
        error("$path: V format version $(vr.version), expected $(V_FORMAT_VERSION). " *
              "v1 blocks span every pair; v2 blocks carry `rows`. Re-run the eval phase " *
              "for this campaign (delete its V_*.jls) rather than mixing formats.")
    size(vr.V) == (length(vr.target_pairs), length(vr.source_pairs)) ||
        error("$path: V shape mismatch")
    return vr
end

function _is_complete_v(path::AbstractString)
    isfile(path) || return false
    try
        load_v_rows(path)
        return true
    catch
        return false
    end
end

# ---------------------------------------------------------------------------
# _atomic_serialize
# ---------------------------------------------------------------------------

function _atomic_serialize(path::AbstractString, obj)
    d = dirname(path)
    isempty(d) || mkpath(d)
    tmp = string(path, ".tmp.", getpid(), "_", rand(UInt32))
    open(io -> serialize(io, obj), tmp, "w")
    mv(tmp, path; force = true)
end

# Atomic text write (tmp + rename); `writer` is called with the open IO. `writer` is the
# first argument (like `open(f, path)`) so callers can use do-block syntax. Text analogue
# of `_atomic_serialize` — shared by the V table and report so every atomic write uses
# the same collision-safe pid+rand tmp name.
function _atomic_write_text(writer, path::AbstractString)
    d = dirname(path)
    isempty(d) || mkpath(d)
    tmp = string(path, ".tmp.", getpid(), "_", rand(UInt32))
    open(writer, tmp, "w")
    mv(tmp, path; force = true)
    return path
end

# Cartesian coordinates (3 x length(gidx)) of integer grid points `gidx` on datagrid `dg`.
function grid_positions(dg, gidx)
    positions = Matrix{Float64}(undef, 3, length(gidx))
    Threads.@threads :dynamic for r in eachindex(gidx)
        g = gidx[r]
        p = grid_point(dg, g[1], g[2], g[3])
        positions[1, r] = p[1]; positions[2, r] = p[2]; positions[3, r] = p[3]
    end
    return positions
end

# ---------------------------------------------------------------------------
# _batch_instances helper
# ---------------------------------------------------------------------------

# OrbitalInstances needed by a batch: the unique orbital ids across the batch's pairs,
# each from its center record. `byid` may come from disk (read_centers) or in-memory
# (enumerate_centers) — both yield center records with .template_id and .steps.
function _insts_for(byid::AbstractDict, spec::BatchSpec)
    need = unique(reduce(vcat, [[p[1], p[2]] for p in spec.pairs]; init = Int[]))
    return Dict(id => OrbitalInstance(id, byid[id].template_id, byid[id].steps) for id in need)
end

function _batch_instances(c::CampaignInput, spec::BatchSpec)
    centers = read_centers(centers_path(c))
    byid = Dict(ct.id => ct for ct in centers)
    return _insts_for(byid, spec)
end

# ---------------------------------------------------------------------------
# solve_batch_core  (in-memory: assemble + solve + pack → BatchResult, no file)
# ---------------------------------------------------------------------------

"""
    solve_batch_core(c, spec, grids, insts) -> BatchResult

Assemble pair densities, build the shared envelope interface, block-GMRES, and pack
the result. No file IO — the caller decides whether to persist.
"""
function solve_batch_core(c::CampaignInput, spec::BatchSpec,
        grids::AbstractVector, insts::AbstractDict{Int,OrbitalInstance})
    b = assemble_lattice_batch(grids, insts, spec.pairs;
        support_rtol = c.solve["support_rtol"])
    return _solve_assembled(c, spec, b)
end

# The solve of a batch whose pair densities `b` are assembled (or read from prepare's file).
function _solve_assembled(c::CampaignInput, spec::BatchSpec, b::LatticeBatch)
    far, near = campaign_backend(c)
    res = solve_dielectric_lattice_batch(c.boxes, c.epses, c.eps_out, b;
        far = far, near = near,
        n_quad = Int(c.solve["n_quad"]), rhs_atol = c.solve["rhs_tol"],
        l_ec = campaign_l_ec(c), fmm_tol = c.solve["lhs_tol"],
        up_tol = c.solve["lhs_tol"], gmres_rtol = c.solve["gmres_rtol"], max_depth = Int(c.solve["max_depth"]))
    stats = Dict{String,Any}(
        "niter" => res.stats.niter, "dof" => size(res.sigma, 1),
        "n_support" => length(b.gidx), "K" => length(spec.pairs),
        "hostname" => gethostname())
    return BatchResult(BATCH_FORMAT_VERSION, spec.batch_id, b.pair_ids,
        b.gidx, b.weights, b.densities, res.interface, res.sigma, stats)
end

# ---------------------------------------------------------------------------
# solve_batch  (file-based wrapper around solve_batch_core)
# ---------------------------------------------------------------------------

"""
    solve_batch(c::CampaignInput, batch_id) -> path | nothing

Solve phase for one batch: read its pair densities from `prepare`'s file (or assemble
them if there is none), envelope-refine ONE shared interface, block-GMRES, write the
BatchResult atomically. Skips if output already exists.
"""
function solve_batch(c::CampaignInput, batch_id::Int)
    out = batch_path(c, batch_id)
    if is_complete_batch(out)
        @info "solve_batch: already complete, skipping" batch_id
        return nothing
    end
    t0 = time()
    found = filter(b -> b.batch_id == batch_id, read_manifest(manifest_path(c)))
    isempty(found) && error("batch_id=$batch_id not found in manifest $(manifest_path(c))")
    spec = only(found)
    temps = load_templates!(c)
    grids = [t[2] for t in temps]
    rp = rho_path(c, batch_id)
    cached = is_complete_rho(rp)
    b = cached ? _lattice_batch(load_rho_batch(rp), grids[1]) :
        assemble_lattice_batch(grids, _batch_instances(c, spec), spec.pairs;
                               support_rtol = c.solve["support_rtol"])
    t_setup = time() - t0

    br = _solve_assembled(c, spec, b)
    # patch timing into stats
    br.stats["densities"] = cached ? "prepare" : "assembled"
    br.stats["t_setup"] = t_setup
    br.stats["t_total"] = time() - t0

    save_batch_result(out, br)
    @info "solve_batch: done" batch_id dof=br.stats["dof"] K=br.stats["K"] t_total=br.stats["t_total"]
    return out
end

# ---------------------------------------------------------------------------
# the contraction store (in memory, or from prepare's files)
# ---------------------------------------------------------------------------

# Per pair, in batch order: its id, the rows of its batch's support in the target set (one
# vector shared by the batch's pairs) and the contraction vector `w .* ρ`. `parts` have fields
# `pair_ids` and `tw` (one vector per pair); `rows[k]` belongs to `parts[k]`.
function _store_from(parts::AbstractVector, rows::AbstractVector)
    pair_ids = Tuple{Int,Int}[]
    t_idx    = Vector{Vector{Int}}()
    tw       = Vector{Vector{Float64}}()
    for (p, r) in zip(parts, rows), k in eachindex(p.pair_ids)
        push!(pair_ids, p.pair_ids[k])
        push!(t_idx, r)
        push!(tw, p.tw[k])
    end
    return (; pair_ids, t_idx, tw)
end

_contraction_vectors(p) = [p.weights .* p.densities[:, k] for k in eachindex(p.pair_ids)]

"""
    _targets_and_store(parts, dg) -> (targets, store)

The shared eval target set `(; gidx, positions, rows)` and the contraction store
`(; pair_ids, t_idx, tw)` from per-batch parts in batch order, each with fields
`pair_ids, gidx, weights, densities` (BatchResults or LatticeBatches). The in-memory
counterpart of `prepare`'s files; no file IO.
"""
function _targets_and_store(parts::AbstractVector, dg)
    gidx, positions, rows = _merge_supports([p.gidx for p in parts], dg)
    store = _store_from([(; p.pair_ids, tw = _contraction_vectors(p)) for p in parts], rows)
    return (; gidx, positions, rows), store
end

# process-local cache of the target set and the store, so a worker evaluating several batches
# reads them once: root => ((targets mtime, manifest mtime), targets, store)
const STORE_CACHE = Dict{String,Any}()

"""
    _load_targets_store(c) -> (targets, store)

`prepare`'s target set and the contraction store `(; pair_ids, t_idx, tw)` of every pair, in
manifest batch order, from its density files (read on all threads). Cached per process.
"""
function _load_targets_store(c::CampaignInput)
    isfile(targets_path(c)) || error("$(targets_path(c)) not found; run prepare(c) first")
    key = (mtime(targets_path(c)), mtime(manifest_path(c)))
    hit = get(STORE_CACHE, c.root, nothing)
    hit !== nothing && hit[1] == key && return hit[2], hit[3]
    targets = open(deserialize, targets_path(c))
    batches = read_manifest(manifest_path(c))
    haskey(targets, :rows) && targets.batch_ids == [b.batch_id for b in batches] ||
        error("$(targets_path(c)) is not prepare's target set for this manifest; delete it and re-run prepare(c)")
    parts = Vector{Any}(undef, length(batches))
    Threads.@threads :dynamic for k in eachindex(batches)
        r = load_rho_batch(rho_path(c, batches[k].batch_id))
        parts[k] = (; r.pair_ids, tw = _contraction_vectors(r))
    end
    store = _store_from(parts, targets.rows)
    empty!(STORE_CACHE)                     # one campaign at a time: the store can be tens of GB
    STORE_CACHE[c.root] = (key, targets, store)
    return targets, store
end

# ---------------------------------------------------------------------------
# eval_batch_core  (in-memory: Φ-eval + contraction → (source_pairs, V), no file)
# ---------------------------------------------------------------------------

"""
    eval_batch_core(br, targets, store, dg, c) -> (source_pairs, V, rows, n_targets_used)

Evaluate `Φ_a = u_inc[ρ_a] + u[σ_a]` at the shared target set, then contract against every
stored pair density. Returns the batch's source pairs, the `n_pairs × K` block, the global row
indices it covers (all of them) and the target count. No file IO.

Every batch evaluates every row. A symmetry-restricted variant existed briefly -- V[a,b] =
V[b,a], so a batch need only own rows `>= min` of its own columns, with `assemble_v` mirroring
the rest -- and it was removed after measurement, because it was a large net loss:

  * it did cut the potential evaluation, 18.98 -> 11.19 G source-points (41%), about 2.4
    node-hours on the 198-orbital campaign;
  * but a batch's rows then cover only a SUBSET of the shared target set, so the contraction
    needed a `Dict` remapping every global target index into the subset -- built per batch (up
    to 7.3M entries) and probed once per target per row.

Measured on lattice_conv_l3_eps2.4_kb31 batch 1 (K = 31, full target set): the potential
evaluation takes 235 s standalone, while the campaign's `t_phi` for that same batch was 1896 s.
The 1661 s difference is this remapping and the serial loop around it -- 87% of the batch, to
save 2.4 node-hours across the campaign. The docstring of the removed function asserted the
opposite ("the saving is NOT in the contractions -- those are cheap dot products"); it was never
measured.

Evaluating every row also makes the eval cost `n_pairs × n_targets`, hence independent of the
batching, and it removes a second-order accuracy concern: with subsets, each batch refined its
interface (the former `_refine_interface_for_targets`) against a DIFFERENT target set, so the quadrature a
given entry received depended on which batch happened to own it.

`assemble_v` then mirrors nothing, and its `max_rel_asym` recovers its full meaning as an
end-to-end check: every off-diagonal entry is computed twice, independently.
"""
function eval_batch_core(br::BatchResult, targets, store, dg, c::CampaignInput)
    K = length(br.pair_ids)
    pos = grid_positions(dg, br.gidx)
    At, Bt, Ct = true_cell_vectors(dg)
    lb = ((At[1] / dg.nx, At[2] / dg.nx, At[3] / dg.nx),
          (Bt[1] / dg.ny, Bt[2] / dg.ny, Bt[3] / dg.ny),
          (Ct[1] / dg.nz, Ct[2] / dg.nz, Ct[3] / dg.nz))
    sources = [VolumeSource(copy(pos), copy(br.weights), br.densities[:, k];
                            lattice_basis = lb) for k in 1:K]

    interface = _tensor_box_interface(br.interface)
    Φ = evaluate_batch_potential(interface, br.sigma, sources, targets.positions;
        lhs_tol   = c.solve["lhs_tol"],
        volume_tol = c.solve["volume_tol"],
        c_pad      = c.c_pad,
        screen_boxes = c.boxes, screen_epses = c.epses, screen_eps_out = c.eps_out,
        potential  = campaign_potential(c))

    # Contract directly against the global target indices -- no remapping, which is the whole
    # point of evaluating the full set.
    nP = length(store.pair_ids)
    V  = Matrix{Float64}(undef, nP, K)
    for kl in 1:nP, a in 1:K
        V[kl, a] = dot(store.tw[kl], view(Φ, store.t_idx[kl], a))
    end
    return br.pair_ids, V, collect(1:nP), size(targets.positions, 2)
end

# ---------------------------------------------------------------------------
# eval_batch  (file-based wrapper around eval_batch_core)
# ---------------------------------------------------------------------------

"""
    eval_batch(c::CampaignInput, batch_id) -> path | nothing

Post-eval phase for one batch: rebuild K sources from the BatchResult, evaluate
Φ_a at the shared target set T, contract against every pair density of `prepare`'s
files, write K columns of V atomically. Skips if V file already complete. The target
set and the contraction store are read once per process.
"""
function eval_batch(c::CampaignInput, batch_id::Int)
    out = v_path(c, batch_id)
    if _is_complete_v(out)
        @info "eval_batch: already complete, skipping" batch_id
        return nothing
    end
    t0 = time()
    br = load_batch_result(batch_path(c, batch_id))

    targets, store = _load_targets_store(c)
    temps   = load_templates!(c)
    dg      = temps[1][2]

    t_setup = time() - t0
    t_phi_start = time()
    source_pairs, V, rows, n_tgt_used = eval_batch_core(br, targets, store, dg, c)
    t_phi = time() - t_phi_start

    stats = Dict{String,Any}(
        "t_setup" => t_setup, "t_phi" => t_phi, "t_total" => time() - t0,
        "n_targets" => n_tgt_used, "n_targets_used" => n_tgt_used,
        "n_rows" => length(rows), "hostname" => gethostname())
    save_v_rows(out, batch_id, source_pairs, store.pair_ids[rows], V, stats; rows = rows)
    @info "eval_batch: done" batch_id n_targets=n_tgt_used t_phi=t_phi t_total=stats["t_total"]
    return out
end

# ---------------------------------------------------------------------------
# assemble_v
# ---------------------------------------------------------------------------

"""
    assemble_v(c::CampaignInput) -> (; max_rel_asym, n)

Final phase (single process): gather all V files into the dense `n_pairs × n_pairs`
matrix, write `V_full.tsv` and `report.txt` with the max-rel-asymmetry diagnostic.
"""
function assemble_v(c::CampaignInput)
    batches = read_manifest(manifest_path(c))
    missing_ids = [b.batch_id for b in batches if !_is_complete_v(v_path(c, b.batch_id))]
    isempty(missing_ids) || error("assemble_v: unevaluated batches: $missing_ids — run eval_batch for each first")

    # pair ids and charges Σ w ρ from the density-file headers (manifest batch order)
    hs       = [load_rho_header(rho_path(c, b.batch_id)) for b in batches]
    pair_ids = reduce(vcat, [h.pair_ids for h in hs])
    tw_sum   = reduce(vcat, [h.tw_sum for h in hs])
    col      = Dict(p => i for (i, p) in enumerate(pair_ids))
    n        = length(pair_ids)
    V        = fill(NaN, n, n)
    for b in batches
        vr = load_v_rows(v_path(c, b.batch_id))
        vr.target_pairs == pair_ids[vr.rows] || error("V_$(b.batch_id): target ordering mismatch")
        for (k, sp) in enumerate(vr.source_pairs)
            V[vr.rows, col[sp]] = vr.V[:, k]
        end
    end
    # With every batch filling every row, nothing is mirrored and `overlap` covers every
    # off-diagonal entry, so max_rel_asym is once again a genuine end-to-end check: V[i,j] and
    # V[j,i] are computed by different batches, from different interfaces and sigmas. The mirror
    # is kept for V files written by the symmetry-restricted variant, where it was load-bearing.
    n_mirrored = 0
    overlap = Float64[]
    for i in 1:n, j in 1:n
        if isnan(V[i, j]) && !isnan(V[j, i])
            V[i, j] = V[j, i]; n_mirrored += 1
        elseif !isnan(V[i, j]) && !isnan(V[j, i]) && i != j
            push!(overlap, abs(V[i, j] - V[j, i]))
        end
    end
    any(isnan, V) && error("assemble_v: missing entries after mirroring " *
                           "(run eval for all batches first)")

    scale        = maximum(abs.(V))
    max_rel_asym = isempty(overlap) ? NaN : maximum(overlap) / scale
    write_v_table(joinpath(c.root, "V_full.tsv"), pair_ids, V)

    # eV-unit tensor: V_eV[a,b] = V_raw[a,b] * 4π * E2 / (‖φ_i‖‖φ_j‖ · ‖φ_k‖‖φ_l‖), where
    # pair a=(i,j), b=(k,l), E2 = e^2/(4πε0) = 14.3996 eV·Å, and ‖φ_i‖² = ∫φ_i² is the orbital
    # norm taken from the onsite pair (i,i) density norm (Σ w ρ_ii). NOTE: normalize by the
    # ORBITAL norms, NOT the per-pair density norm ∫ρ_ij — the latter is the orbital OVERLAP,
    # which →0 (and can be negative) for distant pairs and blows up the off-diagonal eV values.
    E2 = 14.3996
    orbn2 = Dict{Int,Float64}()
    for (a, p) in enumerate(pair_ids); p[1] == p[2] && (orbn2[p[1]] = tw_sum[a]); end
    all(haskey(orbn2, p[1]) && haskey(orbn2, p[2]) for p in pair_ids) ||
        error("assemble_v: eV normalization needs an onsite (i,i) pair for every orbital")
    nrm = [sqrt(orbn2[p[1]] * orbn2[p[2]]) for p in pair_ids]   # ‖φ_i‖‖φ_j‖ for pair (i,j)
    V_eV = Matrix{Float64}(undef, n, n)
    for a in 1:n, bb in 1:n
        V_eV[a, bb] = V[a, bb] * 4π * E2 / (nrm[a] * nrm[bb])
    end
    _atomic_serialize(joinpath(c.root, "V_full_eV.jls"),
        (; pair_ids = pair_ids, V = V_eV, orbital_norms = orbn2, unit = "eV",
           E2_eV_Ang = E2, normalization = "orbital"))
    write_v_table(joinpath(c.root, "V_full_eV.tsv"), pair_ids, V_eV)

    report = sprint() do io
        println(io, "campaign: $(c.name)")
        println(io, "pairs: $n   batches: $(length(batches))")
        println(io, "max|V| (raw): $scale")
        println(io, "max rel asymmetry over independently computed pairs: $max_rel_asym" *
                    (isnan(max_rel_asym) ? "  (no overlap; every off-diagonal entry mirrored)" : ""))
        println(io, "entries filled by symmetry: $n_mirrored of $(n*n)")
        println(io, "max|V| (eV):  $(maximum(abs.(V_eV)))")
        println(io, "onsite V[1,1] (eV): $(V_eV[1,1])")
    end
    _atomic_write_text(io -> print(io, report), joinpath(c.root, "report.txt"))
    @info "assemble_v: done" n max_rel_asym
    return (; max_rel_asym, n, V_eV, pair_ids)
end

# ---------------------------------------------------------------------------
# four_index_integrals  (fully in-memory — no files written)
# ---------------------------------------------------------------------------

"""
    four_index_integrals(c::CampaignInput) -> (; pair_ids, V)

Run the full four-index pipeline in memory (no files written).  Reuses the same
`*_core` functions as the file-based phases to guarantee identical numerics.
"""
function four_index_integrals(c::CampaignInput)
    centers, _, batches = _centers_pairs_batches(c)
    byid    = Dict(ct.id => ct for ct in centers)
    temps   = load_templates!(c)
    grids   = [t[2] for t in temps]
    dg      = grids[1]

    brs = [solve_batch_core(c, spec, grids, _insts_for(byid, spec)) for spec in batches]
    targets, store = _targets_and_store(brs, dg)

    pid = store.pair_ids
    col = Dict(p => i for (i, p) in enumerate(pid))
    V   = fill(NaN, length(pid), length(pid))
    for br in brs
        sp_pairs, Vb, rows, _ = eval_batch_core(br, targets, store, dg, c)   # rows = every pair
        for (k, sp) in enumerate(sp_pairs)
            V[rows, col[sp]] = Vb[:, k]
        end
    end
    # Every batch now fills every row, so nothing should be left over; the mirror is retained
    # only as a guard for a partially-filled V, and any NaN after it is a real error.
    for i in 1:length(pid), j in 1:length(pid)
        isnan(V[i, j]) && !isnan(V[j, i]) && (V[i, j] = V[j, i])
    end
    any(isnan, V) && error("four_index_integrals: missing entries after mirroring")
    return (; pair_ids = pid, V)
end

"""
    four_index_integrals(toml_path::AbstractString) -> (; pair_ids, V)

Load a campaign from `toml_path` and run the full four-index pipeline in memory.
"""
four_index_integrals(toml_path::AbstractString) =
    four_index_integrals(load_campaign(toml_path))

# ---------------------------------------------------------------------------
# run_phase stub (implemented by DielectricBIEDistributedExt)
# ---------------------------------------------------------------------------

"""
    run_phase(c, phase; workers=0)

Parallel driver for `:solve`/`:eval` over `pending_batches`. Implemented by the
`DielectricBIEDistributedExt` extension (load `Distributed` + `SlurmClusterManager`).
Without the extension loaded, this errors with a hint.
"""
function run_phase end

"""
    PhaseRunner(toml_path, phase)

Callable mapped over pending batch ids by `run_phase`. Lives in the core package —
not the Distributed extension — because `pmap` serializes its function to workers,
and workers load only `DielectricBIE` (never the extension, which needs
SlurmClusterManager). An extension-owned closure cannot be deserialized there: the
worker hits `KeyError: PkgId(... DielectricBIEDistributedExt) not found`, the
failure wedges the message stream, and `pmap` waits forever.
"""
struct PhaseRunner
    toml::String
    phase::Symbol
end

function (r::PhaseRunner)(id::Integer)
    runner = r.phase === :solve ? solve_batch :
             r.phase === :eval  ? eval_batch  :
             error("PhaseRunner: phase must be :solve or :eval")
    try
        runner(load_campaign(r.toml), id)
        return (id, :ok)
    catch err
        c = load_campaign(r.toml)
        mkpath(logs_dir(c))
        write(joinpath(logs_dir(c), "$(r.phase)_batch_$(lpad(id, 4, '0')).err"),
              sprint(showerror, err, catch_backtrace()))
        rethrow()
    end
end
