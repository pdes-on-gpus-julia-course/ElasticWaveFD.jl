# Selects the `backend` from the environment variable BACKEND (Threads, CUDA or AMDGPU)
using ElasticWaveFD

const backend_name = get(ENV, "BACKEND", "Threads")
if backend_name == "CUDA"
    using CUDA
    const backend = CUDAGPU()
elseif backend_name == "AMDGPU"
    using AMDGPU
    const backend = ROCmGPU()
elseif backend_name == "Threads"
    const backend = ThreadsCPU()
else
    error("unknown BACKEND=$backend_name; use Threads, CUDA or AMDGPU")
end
