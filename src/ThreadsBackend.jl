module ThreadsBackend

using ParallelStencil

@init_parallel_stencil(Threads, Float64, 2)

end
