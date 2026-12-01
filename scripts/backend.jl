# Selects the backend from the environment variable BACKEND (Threads, CUDA or AMDGPU)
const BACKEND_NAME = get(ENV, "BACKEND", "Threads")
if BACKEND_NAME == "CUDA"
    using CUDA
elseif BACKEND_NAME == "AMDGPU"
    using AMDGPU
elseif BACKEND_NAME != "Threads"
    error("unknown BACKEND=$BACKEND_NAME; use Threads, CUDA or AMDGPU")
end
using ElasticWaveFD

const backend = BACKEND_NAME == "Threads" ? ElasticWaveFD.ThreadsBackend :
                Base.get_extension(ElasticWaveFD, Symbol("ElasticWaveFD", BACKEND_NAME, "Ext"))
isnothing(backend) && error("the $BACKEND_NAME extension of ElasticWaveFD did not load")
