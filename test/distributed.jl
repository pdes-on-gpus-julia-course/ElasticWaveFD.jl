# Runs the point pulse with a `Distributed` backend on a `dimx × dimy` (2D) or
# `dimx × dimy × dimz` (3D) process grid and compares it with the serial run. Each process uses
# its default GPU: the launcher assigns one per process (Slurm's `--gpus-per-task=1`), otherwise
# all share one. `Pkg.test` starts it on 2 × 1, 2 × 2 and 2 × 1 × 2 processes; directly, e.g.:
#   BACKEND=Threads mpiexecjl -n 4 --project=test julia test/distributed.jl 2 2
#   BACKEND=Threads mpiexecjl -n 8 --project=test julia test/distributed.jl 2 2 2
using ElasticWaveFD
using ImplicitGlobalGrid
using Test

include("backend.jl")

# processes per axis: two numbers for 2D, three for 3D
const dims = Tuple(parse.(Int, ARGS))
const N = length(dims)

# global cells per axis, split into whole local grids
const ng = N == 2 ? 126 : 66
const n = map(d -> (ng - 2) ÷ d + 2, dims)
# 2D: the reference case; 3D: a smaller domain and a source with an oblique S axis
const kw = N == 2 ? (;) :
           (; l = (6.0, 6.0, 6.0), xr = (0.8, 0.3, -0.2), ttot = 2.0,
    pulse = PointPulse(; xs = (-0.8, -0.3, 0.2), ε = 0.5, Aψ = (0.05, -0.1, 0.15)))

# serial reference on the same backend, so that the runs agree up to round-off
function serial(; kwargs...)
    s, m, p = setup_point_pulse(backend, ntuple(_ -> ng, N); kw..., kwargs...)
    return (; err = run_point_pulse(s, m, p), p.receiver)
end
const ref = serial()
# 2D only: with a free surface and absorbing layers, which depend on the global position
const boundaries = Boundaries(; free_surface = true, absorbing = 8)
const ref_bc = N == 2 ? serial(; boundaries) : nothing

me, = init_global_grid(n..., ntuple(_ -> 1, 3 - N)...; dimx = dims[1], dimy = dims[2],
    dimz = N == 3 ? dims[3] : 1, select_device = false, quiet = true)

# every process gets the full traces, equal to the serial run up to round-off
same_traces(r, r_ref) = all(k -> maximum(abs, r.U[k] - r_ref.U[k]) <
                                 1e-12 * maximum(abs, r_ref.U[k]), 1:N)

@testset "$(join(dims, "×")) processes, process $me ($backend_name)" begin
    @test (nx_g(), ny_g(), nz_g())[1:N] == ntuple(_ -> ng, N)
    # with and without the exchange hidden behind the interior update, and custom widths
    custom = N == 2 ? (6, 7) : (8, 3, 4)
    @testset "hide_communication = $widths" for widths in (true, custom, false)
        dist = Distributed(backend; hide_communication = widths)
        s, m, p = setup_point_pulse(dist, n; kw...)
        err = run_point_pulse(s, m, p)
        @test same_traces(p.receiver, ref.receiver)
        @test all(isapprox.(err.L2_err, ref.err.L2_err; rtol = 1e-10))
    end
    if N == 2
        @testset "free surface and absorbing layers, hide_communication = $widths" for widths in (true, false)
            s, m, p = setup_point_pulse(
                Distributed(backend; hide_communication = widths), n; boundaries)
            run_point_pulse(s, m, p)
            @test same_traces(p.receiver, ref_bc.receiver)
        end
    end
    @test_throws ArgumentError Distributed(backend; hide_communication = (16, 2))
    # one width more than axes
    let (s, m, p) = setup_point_pulse(
            Distributed(backend; hide_communication = ntuple(_ -> 16, N + 1)), n; kw...)
        @test_throws ArgumentError step!(s, m, p.grid, p.Δt, p.Δt)
    end
    # while a global grid is active, the plain backend instead of `Distributed(backend)` is
    # rejected as it would treat local cells as the whole domain
    @test_throws ArgumentError setup_point_pulse(backend, n; kw...)
end

finalize_global_grid()
