using DielectricBIE
import DielectricBIE as DB
using Test

@testset "_tforeach: each index once, on the threads" begin
    for n in (0, 1, 5, 1000)
        hits = zeros(Int, n)
        DB._tforeach(n) do i
            hits[i] += 1                       # one call per index: no two tasks write one entry
        end
        @test all(==(1), hits)
    end
    # a given order: each of its entries once, none else
    ord = [5, 3, 9, 1]; seen = zeros(Int, 10)
    DB._tforeach(i -> (seen[i] += 1), ord)
    @test seen[ord] == ones(Int, 4) && sum(seen) == 4
    # the threads share the work: with two or more, the indices are not all done by one thread
    if Threads.nthreads() > 1
        who = zeros(Int, 200)
        DB._tforeach(200) do i
            who[i] = Threads.threadid()
            Libc.systemsleep(1e-3)             # holds its thread (no yield): the others take the next indices
        end
        @test length(unique(who)) > 1
    end
    # a failure in f is rethrown
    @test_throws Exception DB._tforeach(i -> i == 3 && error("boom"), 5)
end

@testset "_tforeach leases one workspace per worker task" begin
    hits = zeros(Int, 200)
    workspaces = Vector{Vector{Int}}(undef, length(hits))
    function record(i, workspace)
        push!(workspace, i)
        workspaces[i] = workspace
        hits[i] += 1
        yield()
    end
    new_workspace() = Int[]
    @test applicable(DB._tforeach, record, eachindex(hits), new_workspace)
    if applicable(DB._tforeach, record, eachindex(hits), new_workspace)
        DB._tforeach(record, eachindex(hits), new_workspace)
        @test all(==(1), hits)
        seen = IdDict(w => nothing for w in workspaces)
        @test sort!(reduce(vcat, keys(seen))) == eachindex(hits)
        @test 1 <= length(seen) <= Threads.nthreads()
    end
end
