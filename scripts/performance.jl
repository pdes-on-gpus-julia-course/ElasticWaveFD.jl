include("backend.jl")
using ElasticWaveFD, BenchmarkTools, Printf

function mtcopy!(B, A)
    Threads.@threads for i in eachindex(B, A)
        @inbounds B[i] = A[i]
    end
    return
end

function memcopy_throughput(n; threaded = false)
    A = rand(n)
    B = zeros(n)
    t = threaded ? @belapsed(mtcopy!($B, $A)) : @belapsed(copy!($B, $A))
    return 2 * n * sizeof(Float64) / t / 1e9 # [GB/s]
end

# Peak performance
T_peak = memcopy_throughput(2^26)
@printf("T_peak (memcopy): %.1f GB/s\n\n", T_peak)

# effective throughput of the solver
@printf("%6s %12s %12s %10s\n", "nx", "t_it [ms]", "T_eff [GB/s]", "T_eff/T_peak")
for nx in (256, 512, 1024, 2048)
    s, m, p = setup_point_pulse(nx; backend)

    t_it = @belapsed step!($s, $m, $(p.dx), $(p.dy), $(p.Δt), $(p.Δt))

    A_eff = (2 * 4 + 5) * nx^2 * sizeof(Float64) / 1e9 # [GB]
    T_eff = A_eff / t_it
    @printf("%6d %12.3f %12.2f %10.2f\n", nx, 1e3 * t_it, T_eff, T_eff / T_peak)
end
