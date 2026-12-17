"""
    active_processes() -> Integer

Number of processes of the active ImplicitGlobalGrid grid, 0 without one.
"""
function active_processes end

"""
    partition(backend, n) -> (; offset, nglobal, owned)

Where the local grid of `n` cells lies in the global grid, as the fields of the same names in
[`Grid`](@ref). A backend that is not [`Distributed`](@ref) is a single process with the whole
grid.
"""
function partition(backend::Backend, n::NTuple{N, Int}) where {N}
    if applicable(active_processes) && active_processes() > 1
        throw(ArgumentError("a global grid on $(active_processes()) processes is active; \
                             pass `Distributed($backend)`"))
    end
    return (; offset = ntuple(_ -> 0, N), nglobal = n, owned = map(n -> 1:n, n))
end

"""
    exchange_halo!(backend::Distributed, A...)

Update the halo of the arrays `A` from the neighbouring processes.
"""
function exchange_halo! end

"""
    combine_traces!(backend, traces...)

Sum the receiver traces over all processes, in place on each.
"""
combine_traces!(::Backend, traces...) = nothing
