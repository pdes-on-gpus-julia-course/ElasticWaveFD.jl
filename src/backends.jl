"""
Backend the fields live on. Each device type has a backend module, compiled with that
ParallelStencil backend, which adds the constructors that allocate on it and `step!`.
`adapt(backend, x)` converts the arrays in `x` (an array, a `State`, a `Material`) to
its backend arrays (e.g. CuArray).
"""
abstract type Backend end

"""CPU, multithreaded with `Base.Threads`; start Julia with `-t N`."""
struct ThreadsCPU <: Backend end

"""NVIDIA GPU; its backend module is a package extension that loads with `using CUDA`."""
struct CUDAGPU <: Backend end

"""AMD GPU; its backend module is a package extension that loads with `using AMDGPU`."""
struct ROCmGPU <: Backend end

"""
    Distributed(backend; hide_communication = true)

`backend` on each process of a grid split by ImplicitGlobalGrid; needs
`using ImplicitGlobalGrid`, with `init_global_grid(nx, ny, nz)` where `nx`, `ny`, `nz` (cells
including halos, `nz = 1` in 2D) are the local grid sizes. Fields built for it (`State`,
`Material`) are the local arrays of this process, allocated on `backend` with these sizes.

`hide_communication` are the widths of the boundary strips (ParallelStencil's
`boundary_width`), one per axis, that the velocity update computes first, such that the halo
exchange overlaps with the interior updates. Each is at least 3, the distance from the edge
the exchange sends. `true` takes 16 along x and 3 along the other axes; with `false`, the
communication and interior updates are not overlapped, and custom widths can be specified.
The local grid needs more cells than twice the width along each axis (at least 33 along x for
`true`), so that an interior is left to hide the exchange behind; otherwise ParallelStencil
throws an error.
"""
struct Distributed{B <: Backend, W <: Union{Bool, Tuple{Vararg{Int}}}} <: Backend
    backend::B
    hide_communication::W
    function Distributed(backend::B; hide_communication::W = true) where {B <: Backend, W}
        hide_communication isa Bool || all(≥(3), hide_communication) ||
            throw(ArgumentError("hide_communication = $hide_communication: each width must be \
                                 at least 3"))
        return new{B, W}(backend, hide_communication)
    end
end

Adapt.adapt_storage(d::Distributed, A) = Adapt.adapt_storage(d.backend, A)

"""
    boundary_width(backend::Distributed, N) -> Union{Nothing, NTuple{N, Int}}

The widths of `backend.hide_communication` on a grid of `N` axes: (16, 3, …) for `true`,
`nothing` for `false`; an `ArgumentError` if a tuple's length is not `N`.
"""
function boundary_width(backend::Distributed, N)
    widths = backend.hide_communication
    if widths isa Bool
        return widths ? (16, ntuple(_ -> 3, N - 1)...) : nothing
    end
    length(widths) == N ||
        throw(ArgumentError("hide_communication = $widths: need one width per axis ($N)"))
    return widths
end
