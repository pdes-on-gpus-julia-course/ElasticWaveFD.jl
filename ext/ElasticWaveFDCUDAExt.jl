module ElasticWaveFDCUDAExt

using CUDA, ParallelStencil

@init_parallel_stencil(CUDA, Float64, 2)

end
