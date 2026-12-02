# Selects the `backend` from the environment variable BACKEND (Threads, CUDA or AMDGPU), as in
# scripts/backend.jl; a GPU package not yet in the test environment is added to it.
using ElasticWaveFD
using Pkg

const backend_name = get(ENV, "BACKEND", "Threads")
if backend_name == "CUDA"
    isnothing(Base.find_package("CUDA")) && Pkg.add("CUDA")
    import CUDA
    const backend = CUDAGPU()
elseif backend_name == "AMDGPU"
    isnothing(Base.find_package("AMDGPU")) && Pkg.add("AMDGPU")
    import AMDGPU
    const backend = ROCmGPU()
elseif backend_name == "Threads"
    const backend = ThreadsCPU()
else
    error("unknown BACKEND=$backend_name; use Threads, CUDA or AMDGPU")
end
