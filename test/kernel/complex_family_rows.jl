using DielectricBIE
import DielectricBIE as DB
using LinearAlgebra
using Test

isdefined(@__MODULE__, :ComplexPolyhedra) || include("../solver/complex_polyhedra.jl")

function _complex_v_integral(du, L, h, kernel)
    function K(v)
        r² = du^2 + v^2 + h^2
        return (kernel == :sl ? L : h / r²) / (4π * sqrt(r²))
    end
    I, ve, _, _ = DB.quadgk_segbuf_count(K, 0.0, 0.5; rtol = 1e-13)
    ve <= 2e-13 * I || error("v integral did not converge")
    return I
end

# Integrate the exact member on a square of side L, with target (u₀, 1/2, h)
# in panel units. The planar rows use Dᵀ = n·(x - y)/(4π r³). Both kernels
# are positive here, so the last two integrals give ∫ |K| |Re σ| and ∫ |K| |Im σ|.
function _complex_member_reference(α, L, u₀, h, kernel)
    # t = -log(u), u^α |du| = exp(-(1 + α)t) dt. Split at all sign
    # changes of either component and omit only exp(-44) of the envelope mass.
    tmax = 44 / (1 + real(α))
    cuts = collect(0.0:π/(2 * abs(imag(α))):tmax)
    push!(cuts, tmax)
    # Centre the log coordinate on the foot. expm1 preserves u - u₀
    # at the narrow peak, and v below is the offset from its midpoint.
    t₀ = iszero(u₀) ? 0.0 : -log(u₀)
    cuts .-= t₀
    if !iszero(u₀)
        sort!(push!(cuts, -h / u₀, 0.0, h / u₀))
    end
    function integrand(s)
        t = s + t₀
        du = iszero(u₀) ? exp(-t) : u₀ * expm1(-s)
        # Keep Julia 1.13 from inferring both adaptive integrations together.
        I = Base.inferencebarrier(_complex_v_integral)(du, L, h, kernel)::Float64
        a, b = reim(exp(-(1 + α) * t))
        return 2I * DB.SVector(a, b, abs(a), abs(b))
    end
    ref, err, _, _ = DB.quadgk_segbuf_count(integrand, cuts; rtol = 1e-13)
    @test err <= 2e-13 * norm(ref)
    return ref
end

@testset "deep real clusters match fresh moments bitwise" begin
    r = gcq_tensor_rule(edge_gcq_rule([-0.5, -0.4]; tol = 1e-12))
    @test length(r.segs) > 56
    @test first(r.segs)[2] <= 0x1p-56 * r.segs[end-1][2]  # prefix reused by the final cluster
    tables = DB._tensor_near_tables(r)
    ws = DB._NearDirWS()
    G = similar(first(tables.clu))
    for k in eachindex(r.segs)
        pts, _ = DB._moment_map!(G, r, tables, 0.0, 0.0, r.segs[k][2], ws)
        @test reinterpret(UInt64, pts) == reinterpret(UInt64, tables.cx[k])
        @test reinterpret(UInt64, G) == reinterpret(UInt64, tables.clu[k])
    end
end

# Check the solver mesh and the deeper rule from the terminal-mass study.
@testset "near rows integrate oscillatory members, tol = $tol" for tol in (1e-8, 1e-12)
    limit = tol == 1e-8 ? 10tol : 1e-10
    powers = edge_density_powers_complex(-2 + 0.1im, 1.0)
    α = first(powers)
    patches, quads = ComplexPolyhedra.unit_cube(2.0)
    itf, _, _ = polyhedron_mesh(CurvedGeometry(patches), quads; nlev = 1, n_quad = 6, corner = :gcq,
        edge_powers = c -> powers, tol, grid_tol = tol, floor = 1e-9)
    P = first(p for p in itf.panels if p.kind == :edge)
    ru, rv = P.ru, P.rv
    @test ru.pw == real(α)
    @testset "deep clusters agree with direct moments" begin
        tables = DB._tensor_near_tables(ru)
        ws = DB._NearDirWS()
        G = similar(first(tables.clu))
        ns = length(ru.segs)
        for k in (1, ns ÷ 2, ns - 16, ns)
            pts, _ = DB._moment_map!(G, ru, tables, 0.0, 0.0, ru.segs[k][2], ws)
            @test pts == tables.cx[k]
            @test G == tables.clu[k]
        end
    end
    @testset "full cluster integrates the constant kernel" begin
        G = last(DB._tensor_near_tables(ru).clu)
        weights = vec(sum(G; dims = 2))
        @test norm(weights - ru.w, Inf) <= 10tol * norm(ru.w, 1)
        # Also check the small weights in the regularized basis.
        scale = ru.x .^ ru.pw
        @test norm(scale .* (weights - ru.w), Inf) <= 10tol * norm(scale .* ru.w, 1)
    end

    g = DB._near_geom(P)
    L = norm(g.a)
    @test norm(g.b) == L && dot(g.a, g.b) == 0 && iszero(norm(g.c))
    targets = [(u, h) for u in (0.0, 0.5) for h in (1e-2, 1e-4, 1e-6, 1e-8)]
    nt = length(targets)
    normals = repeat(collect(first(P.normals)), 1, nt)
    offsets = L .* normals .* last.(targets)'
    T = DB._NearTargets(first.(targets), fill(0.5, nt), offsets, normals)
    σ = ru.x .^ α
    q = DB._near_config(default_near_quadrature(itf), itf)
    @testset "$kernel" for kernel in (:sl, :dt)
        # Use the operator's planar traversal directly for off-surface targets.
        R = zeros(length(ru.x), nt, length(rv.x))
        DB._near_rows!(R, g, ru, rv, T, DB._NearWS(), Val(kernel);
                       η_leaf = q.η_leaf, max_depth = q.max_depth)
        @testset "u = $u, h = $h" for (i, (u, h)) in enumerate(targets)
            ref = _complex_member_reference(α, L, u, h, kernel)
            row = vec(sum(R[:, i, :]; dims = 2))  # density is constant in v
            @test abs(dot(row, real.(σ)) - ref[1]) / ref[3] <= limit
            @test abs(dot(row, imag.(σ)) - ref[2]) / ref[4] <= limit
        end
    end
end
