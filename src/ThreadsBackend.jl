module ThreadsBackend

using ParallelStencil
import ..ElasticWaveFD: step!

@init_parallel_stencil(Threads, Float64, 2)

include("kernels.jl")

end
