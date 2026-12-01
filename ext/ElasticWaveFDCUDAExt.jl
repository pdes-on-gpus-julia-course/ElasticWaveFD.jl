module ElasticWaveFDCUDAExt

using CUDA, ParallelStencil
using ElasticWaveFD: ElasticWaveFD, State, Material

@init_parallel_stencil(CUDA, Float64, 2)

include("../src/kernels.jl")

end
