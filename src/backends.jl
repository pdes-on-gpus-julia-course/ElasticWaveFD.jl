"""
Backend the fields live on. Each concrete type has a backend module, the kernels compiled with
that ParallelStencil backend, which adds its methods (`State(backend, nx, ny)`, `step!`).
"""
abstract type Backend end

"""CPU, multithreaded with `Base.Threads`; start Julia with `-t N`."""
struct ThreadsCPU <: Backend end

"""NVIDIA GPU; its backend module is a package extension that loads with `using CUDA`."""
struct CUDAGPU <: Backend end

"""AMD GPU; its backend module is a package extension that loads with `using AMDGPU`."""
struct ROCmGPU <: Backend end
