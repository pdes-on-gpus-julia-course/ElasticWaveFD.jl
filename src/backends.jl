"""
Backend the fields live on. Each device type has a backend module, compiled with that
ParallelStencil backend, which adds the constructors that allocate on it and `step!`.
"""
abstract type Backend end

"""CPU, multithreaded with `Base.Threads`; start Julia with `-t N`."""
struct ThreadsCPU <: Backend end

"""NVIDIA GPU; its backend module is a package extension that loads with `using CUDA`."""
struct CUDAGPU <: Backend end

"""AMD GPU; its backend module is a package extension that loads with `using AMDGPU`."""
struct ROCmGPU <: Backend end

"""
    Distributed(backend; hide_communication = (16, 3))

`backend` on each process of a 2D grid split by ImplicitGlobalGrid; needs
`using ImplicitGlobalGrid`, with `init_global_grid(nx, ny, 1)` where `nx`, `ny` (cells
including halos) are the local grid sizes. Fields built for it (`State`, `Material`) are
the local arrays of this process, allocated on `backend` with these sizes.

`hide_communication` are the widths of the boundary strips (ParallelStencil's
`boundary_width`) that the velocity update computes first, such that the halo exchange
overlaps with the interior updates. Both are at least 3, the distance from the edge the
exchange sends. With `nothing`, the communication and interior updates are not overlapped.
"""
struct Distributed{B <: Backend} <: Backend
    backend::B
    hide_communication::Union{Nothing, NTuple{2, Int}}
    function Distributed(backend::B; hide_communication = (16, 3)) where {B <: Backend}
        isnothing(hide_communication) || all(≥(3), hide_communication) ||
            throw(ArgumentError("hide_communication = $hide_communication: each width must be \
                                 at least 3"))
        return new{B}(backend, hide_communication)
    end
end
