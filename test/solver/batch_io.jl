# test/solver/batch_io.jl
using DielectricBIE
using Test

@testset "batch_io" begin
    interface = single_dielectric_box3d(1.0, 1.0, 1.0, 2, 0.5, 2.0, 1.0)
    br = BatchResult(DielectricBIE.BATCH_FORMAT_VERSION, 7,
        [(1, 1), (1, 2)],
        [(1, 1, 1), (2, 1, 1)],
        [0.1, 0.1],
        [1.0 0.0; 0.5 0.25],
        interface,
        ones(DielectricBIE.num_points(interface), 2),
        Dict{String,Any}("niter" => 3, "t_solve" => 1.5))

    mktempdir() do dir
        p = joinpath(dir, "batch_0007.jls")
        @test !is_complete_batch(p)                       # missing file
        save_batch_result(p, br)
        @test is_complete_batch(p)
        @test isempty(filter(f -> occursin(".tmp", f), readdir(dir)))   # tmp cleaned up
        br2 = load_batch_result(p)
        @test br2.version == 2
        @test br2.batch_id == 7
        @test br2.pair_ids == br.pair_ids
        @test br2.gidx == br.gidx
        @test br2.densities == br.densities
        @test br2.interface.panels[1].points == interface.panels[1].points
        @test br2.sigma == br.sigma
        @test br2.stats["niter"] == 3

        # corrupted file -> incomplete, load throws
        open(p, "w") do io; write(io, "garbage"); end
        @test !is_complete_batch(p)
        @test_throws Exception load_batch_result(p)

        # An unsupported format is rejected before reading a payload.
        write(p, b"DBI", UInt8(DielectricBIE.BATCH_FORMAT_VERSION + 1))
        @test_throws "format version $(DielectricBIE.BATCH_FORMAT_VERSION + 1)" load_batch_result(p)
        @test !is_complete_batch(p)
    end
end

# Written before the FlatPanel removal using Julia serialization without a batch header.
@testset "legacy solved batch" begin
    fixture = joinpath(@__DIR__, "..", "fixtures", "batch_format1.hex")
    hex = join(split(read(fixture, String)))
    mktempdir() do dir
        path = joinpath(dir, "batch_0007.jls")
        message = "solved batch files written before the FlatPanel removal (format version 1)"
        write(path, hex2bytes(hex))
        @test_throws message load_batch_result(path)
        @test !is_complete_batch(path)

        # Changing the payload's missing type does not change the format diagnostic.
        other = replace(hex, bytes2hex(codeunits("FlatPanel")) => bytes2hex(codeunits("OtherType")))
        @test other != hex
        write(path, hex2bytes(other))
        @test_throws message load_batch_result(path)

        # The current header lets the reader reach the independent missing-type diagnostic.
        write(path, b"DBI", UInt8(DielectricBIE.BATCH_FORMAT_VERSION), hex2bytes(other))
        @test_throws "unavailable serialized name `OtherType`" load_batch_result(path)
    end
end
