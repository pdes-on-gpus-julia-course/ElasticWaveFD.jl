module ElasticWaveFDAMDGPUExt

using AMDGPU, ParallelStencil
using ElasticWaveFD: ElasticWaveFD, State, Material, ROCmGPU

@init_parallel_stencil(AMDGPU, Float64, 2, inbounds = true)

const BackendType = ROCmGPU

include("../src/constructors.jl")
include("../src/kernels.jl")

end
