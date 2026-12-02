# Fields of a `Distributed` backend are allocated like those of the backend it wraps.
State(d::Distributed, nx::Integer, ny::Integer) = State(d.backend, nx, ny)
function Material(d::Distributed, nx::Integer, ny::Integer, ρ0::Real, vp::Real, vs::Real)
    return Material(d.backend, nx, ny, ρ0, vp, vs)
end

"""
    active_processes() -> Integer

Number of processes of the active ImplicitGlobalGrid grid, 0 without one.
"""
function active_processes end

"""
    partition(backend, nx, ny) -> (; offset, nglobal, owned)

Where the local `nx × ny` cells lie in the global grid: index `i` here is global cell
`offset[d] + i` of `nglobal[d]` along dimension `d`. `owned[d]` are the local cell indices this
process owns, so that every global cell has exactly one owner. A backend that is not
[`Distributed`](@ref) is a single process with the whole grid.
"""
function partition(backend::Backend, nx, ny)
    if applicable(active_processes) && active_processes() > 1
        throw(ArgumentError("a global grid on $(active_processes()) processes is active; \
                             pass `Distributed($backend)`"))
    end
    return (; offset = (0, 0), nglobal = (nx, ny), owned = (1:nx, 1:ny))
end

"""
    exchange_halo!(backend::Distributed, A...)

Update the halo of the arrays `A` from the neighbouring processes.
"""
function exchange_halo! end

"""
Width of the boundary strips of the velocity update that `@hide_communication` computes before
the halo exchange: at least 3, the distance from the edge of the planes the exchange sends.
"""
const boundary_width = (16, 3)

"""
    combine_traces!(backend, traces...)

Sum the receiver traces over all processes, in place on each.
"""
combine_traces!(::Backend, traces...) = nothing
