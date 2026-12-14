# Dynamic self-scheduling on Julia's threads. `Threads.@threads` (:static or :dynamic) hands each thread one
# contiguous block of the iterations, so iterations of uneven cost (panels with many near targets, rows of edge
# panels) leave most threads idle while a few finish their blocks; `:greedy` needs Julia 1.11.

# Time the same build after serial compilation in a multithreaded process. The
# override is local to the calling task and is restored even if its build fails.
const _SERIAL_TFOREACH = gensym(:serial_tforeach)
_with_serial_tforeach(f) = task_local_storage(f, _SERIAL_TFOREACH, true)
_tforeach_nthreads() = get(task_local_storage(), _SERIAL_TFOREACH, false) === true ? 1 : Threads.nthreads()

"""
    _tforeach(f, order)
    _tforeach(f, n)

`f(i)` for every `i` in `order` (or `1:n`) on Julia's threads: one task per thread, each taking the next index of
`order` as it finishes one, so put the costly iterations first. A failure in `f` is rethrown.
"""
_tforeach(f, order::AbstractVector{<:Integer}) = _tforeach((i, _) -> f(i), order, () -> nothing)

# A worker task owns its workspace even when Julia migrates the task.
function _tforeach(f::F, order::AbstractVector{<:Integer}, make_workspace::G) where {F,G}
    n = length(order)
    iszero(n) && return nothing
    nt = min(_tforeach_nthreads(), n)
    if nt == 1
        workspace = make_workspace()
        foreach(i -> f(i, workspace), order)
        return nothing
    end
    next = Threads.Atomic{Int}(1)
    @sync for _ in 1:nt
        Threads.@spawn begin
            local workspace = make_workspace()
            while true
                j = Threads.atomic_add!(next, 1)
                j > n && break
                f(order[j], workspace)
            end
        end
    end
    return nothing
end
_tforeach(f, n::Integer) = _tforeach(f, 1:n)
