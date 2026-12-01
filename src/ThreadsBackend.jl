module ThreadsBackend

using ParallelStencil
import ..ElasticWaveFD: step!
using ..ElasticWaveFD: State, Material

@init_parallel_stencil(Threads, Float64, 2)

include("kernels.jl")

end
