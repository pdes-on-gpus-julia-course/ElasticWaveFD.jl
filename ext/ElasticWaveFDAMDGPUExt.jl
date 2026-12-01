module ElasticWaveFDAMDGPUExt

using AMDGPU, ParallelStencil
import ElasticWaveFD: step!
using ElasticWaveFD: State, Material

@init_parallel_stencil(AMDGPU, Float64, 2)

include("../src/kernels.jl")

end
