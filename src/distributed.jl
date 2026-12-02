# Fields of a `Distributed` backend are allocated like those of the backend it wraps.
State(d::Distributed, nx::Integer, ny::Integer) = State(d.backend, nx, ny)
function Material(d::Distributed, nx::Integer, ny::Integer, ρ0::Real, vp::Real, vs::Real)
    return Material(d.backend, nx, ny, ρ0, vp, vs)
end

"""
    partition(backend, nx, ny) -> (; offset, nglobal, owned)

Where the local `nx × ny` cells lie in the global grid: index `i` here is global cell
`offset[d] + i` of `nglobal[d]` along dimension `d`. `owned[d]` are the local cell indices this
process owns, so that every global cell has exactly one owner. A backend that is not
[`Distributed`](@ref) is a single process with the whole grid.
"""
function partition(::Backend, nx, ny)
    return (; offset = (0, 0), nglobal = (nx, ny), owned = (1:nx, 1:ny))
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
