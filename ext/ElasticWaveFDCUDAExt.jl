module ElasticWaveFDCUDAExt

using CUDA, ParallelStencil
using ElasticWaveFD: ElasticWaveFD, State, Material, CUDAGPU

@init_parallel_stencil(CUDA, Float64, 2)

const BackendType = CUDAGPU

include("../src/constructors.jl")
include("../src/kernels.jl")

end
