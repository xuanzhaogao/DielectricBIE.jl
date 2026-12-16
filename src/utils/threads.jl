# Dynamic self-scheduling on Julia's threads. `Threads.@threads` (:static or :dynamic) hands each thread one
# contiguous block of the iterations, so iterations of uneven cost (panels with many near targets, rows of edge
# panels) leave most threads idle while a few finish their blocks; `:greedy` needs Julia 1.11.

# Share the warning with the worker tasks of one curved build.
const _CURVED_NORMAL_WARNING = gensym(:curved_normal_warning)
_curved_normal_warning() = get(task_local_storage(),_CURVED_NORMAL_WARNING,nothing)
_with_curved_normal_warning(f, ::Nothing) = f()
_with_curved_normal_warning(f, flag::Threads.Atomic{Bool}) = task_local_storage(f,_CURVED_NORMAL_WARNING,flag)

"""
    _tforeach(f, order)
    _tforeach(f, n)

`f(i)` for every `i` in `order` (or `1:n`) on Julia's threads: one task per thread, each taking the next index of
`order` as it finishes one, so put the costly iterations first. A failure in `f` is rethrown.
"""
function _tforeach(f, order::AbstractVector{<:Integer})
    n = length(order)
    nt = min(Threads.nthreads(), n)
    if nt <= 1
        foreach(f, order)
        return nothing
    end
    next = Threads.Atomic{Int}(1)
    warning = _curved_normal_warning()
    @sync for _ in 1:nt
        Threads.@spawn _with_curved_normal_warning(warning) do
            while true
                j = Threads.atomic_add!(next, 1)
                j > n && break
                f(order[j])
            end
        end
    end
    return nothing
end
_tforeach(f, n::Integer) = _tforeach(f, 1:n)
