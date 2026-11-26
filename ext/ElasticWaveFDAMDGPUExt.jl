module ElasticWaveFDAMDGPUExt

using AMDGPU, ParallelStencil

@init_parallel_stencil(AMDGPU, Float64, 2)

end
