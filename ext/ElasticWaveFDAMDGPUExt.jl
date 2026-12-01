module ElasticWaveFDAMDGPUExt

using AMDGPU, ParallelStencil
using ElasticWaveFD: ElasticWaveFD, State, Material

@init_parallel_stencil(AMDGPU, Float64, 2)

include("../src/kernels.jl")

end
