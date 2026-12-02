"""
Backend the fields live on. Each device type has a backend module, the kernels compiled with
that ParallelStencil backend, which adds its methods (`State(backend, nx, ny)`, `step!`).
"""
abstract type Backend end

"""CPU, multithreaded with `Base.Threads`; start Julia with `-t N`."""
struct ThreadsCPU <: Backend end

"""NVIDIA GPU; its backend module is a package extension that loads with `using CUDA`."""
struct CUDAGPU <: Backend end

"""AMD GPU; its backend module is a package extension that loads with `using AMDGPU`."""
struct ROCmGPU <: Backend end

"""
    Distributed(backend)

`backend` on each process of a grid split by ImplicitGlobalGrid; needs
`using ImplicitGlobalGrid`, with `init_global_grid(nx, ny, 1)` where `nx`, `ny` (cells
including halos) are the local grid sizes.
"""
struct Distributed{B <: Backend} <: Backend
    backend::B
end
