using DielectricBIE, Test, TOML
isdefined(@__MODULE__, :write_fixture_campaign) || include("fixture_campaign.jl")

@testset "campaign_small_vs_old" begin
    old = TOML.parsefile(joinpath(@__DIR__, "..", "fixtures", "campaign_small_flat.toml"))
    V_old = reduce(hcat, old["V_columns"])
    mktempdir() do dir
        c = load_campaign(write_fixture_campaign(dir))
        res = four_index_integrals(c)
        @test res.pair_ids == Tuple.(old["pair_ids"])
        delta = maximum(abs, res.V - V_old)
        relative = delta / maximum(abs, V_old)
        @info "campaign_small_vs_old" delta relative lhs_tol = c.solve["lhs_tol"] gmres_rtol = c.solve["gmres_rtol"]
        # Compare the quadrature migration at the configured operator tolerance.
        @test relative <= c.solve["lhs_tol"]
    end
end
