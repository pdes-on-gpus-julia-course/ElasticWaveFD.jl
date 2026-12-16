# Performance: effective memory throughput T_eff = A_eff / t_it of one time step, compared with
# throughput of a plain mem copy (T_peak) on the same backend.
#   julia -t auto --project=scripts scripts/performance.jl          # CPU, all cores
#   BACKEND=CUDA julia --project=scripts scripts/performance.jl     # NVIDIA GPU
include("backend.jl")
using ElasticWaveFD, BenchmarkTools, Printf

# used to get the right data type because ParallelStencil is not loaded here
const backend_module = backend_name == "Threads" ? ElasticWaveFD.ThreadsBackend :
                       Base.get_extension(ElasticWaveFD, Symbol(:ElasticWaveFD, backend_name, :Ext))

# helper to let GPU operations later work synchronously
synchronize(::ThreadsCPU) = nothing
if backend_name == "CUDA"
    synchronize(::CUDAGPU) = CUDA.synchronize()
elseif backend_name == "AMDGPU"
    synchronize(::ROCmGPU) = AMDGPU.synchronize()
end

# copy on the CPU
function mtcopy!(B, A)
    Threads.@threads for i in eachindex(B, A)
        @inbounds B[i] = A[i]
    end
    return
end
# on the CPU, decide between multithreaded and single-threaded copy; on the GPU copy and sync
backend_copy!(::ThreadsCPU, B, A) = Threads.nthreads() > 1 ? mtcopy!(B, A) : copyto!(B, A)
backend_copy!(b, B, A) = (copyto!(B, A); synchronize(b))

"""
    memcopy_throughput(backend, n)

Throughput [GB/s] of copying `n` Float64 on `backend` (one read and one write per element).
"""
function memcopy_throughput(backend, n)
    A = backend_module.Data.Array(rand(n))
    B = similar(A)
    t = @belapsed backend_copy!($backend, $B, $A) seconds=1
    return 2 * n * sizeof(Float64) / t / 1e9 # [GB/s]
end

# Peak performance
T_peak = memcopy_throughput(backend, 2^26)
n_threads = backend_name == "Threads" ? Threads.nthreads() : "GPU run"
@printf("backend: %s, threads: %s, T_peak (memcopy): %.1f GB/s\n\n",
    backend_name, n_threads, T_peak)

# effective throughput of the solver
@printf("%6s %12s %12s %10s\n", "nx", "t_it [ms]", "T_eff [GB/s]", "T_eff/T_peak")
for nx in (256, 512, 1024, 2048)
    s, m, p = setup_point_pulse(backend, nx)

    dx, dy = p.grid.d
    t_it = @belapsed step!($backend, $s, $m, $dx, $dy, $(p.Δt), $(p.Δt)) seconds=1

    A_eff = (2 * 4 + 5) * nx^2 * sizeof(Float64) / 1e9 # [GB]
    T_eff = A_eff / t_it
    @printf("%6d %12.3f %12.2f %10.2f\n", nx, 1e3 * t_it, T_eff, T_eff / T_peak)
end
