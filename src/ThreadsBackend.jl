module ThreadsBackend

using ParallelStencil
using ..ElasticWaveFD: ElasticWaveFD, State, Material, ThreadsCPU

@init_parallel_stencil(Threads, Float64, 2)

const BackendType = ThreadsCPU

include("constructors.jl")
include("kernels.jl")

end
