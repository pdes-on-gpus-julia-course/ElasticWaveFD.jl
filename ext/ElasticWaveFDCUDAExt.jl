module ElasticWaveFDCUDAExt

using CUDA, ParallelStencil
import ElasticWaveFD: step!
using ElasticWaveFD: State, Material

@init_parallel_stencil(CUDA, Float64, 2)

include("../src/kernels.jl")

end
