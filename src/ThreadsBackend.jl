module ThreadsBackend

using ParallelStencil
using ..ElasticWaveFD: ElasticWaveFD, State, Material

@init_parallel_stencil(Threads, Float64, 2)

include("kernels.jl")

end
