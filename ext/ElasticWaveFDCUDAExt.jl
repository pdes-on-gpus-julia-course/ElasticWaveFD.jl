module ElasticWaveFDCUDAExt

using CUDA, ParallelStencil
import ..ElasticWaveFD: step!

@init_parallel_stencil(CUDA, Float64, 2)

include("../src/kernels.jl")

end
