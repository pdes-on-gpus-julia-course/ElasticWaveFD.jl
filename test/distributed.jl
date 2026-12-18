# Runs the point pulse with a `Distributed` backend on a `dimx × dimy` process grid and compares
# it with the serial run. Each process uses its default GPU: the launcher assigns one per
# process (Slurm's `--gpus-per-task=1`), otherwise all share one. `Pkg.test` starts it on 2 × 1
# and 2 × 2 processes; directly, e.g.:
#   BACKEND=Threads mpiexecjl -n 4 --project=test julia test/distributed.jl 2 2
using ElasticWaveFD
using ImplicitGlobalGrid
using Test

include("backend.jl")

const dimx, dimy = parse.(Int, ARGS)

# global cells per dimension, split into whole local grids
const nxg = 126
const nx, ny = (nxg - 2) ÷ dimx + 2, (nxg - 2) ÷ dimy + 2

# serial reference on the same backend, so that the runs agree up to round-off
const ref = let (s, m, p) = setup_point_pulse(backend, nxg)
    (; err = run_point_pulse(s, m, p), p.receiver)
end
# the same with a free surface and absorbing layers, which depend on the global position
const boundaries = Boundaries(; free_surface = true, absorbing = 8)
const ref_bc = let (s, m, p) = setup_point_pulse(backend, nxg; boundaries)
    run_point_pulse(s, m, p)
    p.receiver
end

me, = init_global_grid(nx, ny, 1; dimx, dimy, select_device = false, quiet = true)

@testset "$(dimx)×$(dimy) processes, process $me ($backend_name)" begin
    @test (nx_g(), ny_g()) == (nxg, nxg)
    # with and without the exchange hidden behind the interior update
    @testset "hide_communication = $widths" for widths in (true, (6, 7), false)
        dist = Distributed(backend; hide_communication = widths)
        s, m, p = setup_point_pulse(dist, (nx, ny))
        err = run_point_pulse(s, m, p)
        # every process gets the full traces, equal to the serial run up to round-off
        r, r_ref = p.receiver, ref.receiver
        @test maximum(abs, r.U[1] - r_ref.U[1]) < 1e-12 * maximum(abs, r_ref.U[1])
        @test maximum(abs, r.U[2] - r_ref.U[2]) < 1e-12 * maximum(abs, r_ref.U[2])
        @test err.L2_err[1] ≈ ref.err.L2_err[1] rtol = 1e-10
        @test err.L2_err[2] ≈ ref.err.L2_err[2] rtol = 1e-10
    end
    @testset "free surface and absorbing layers, hide_communication = $widths" for widths in (
        true, false)
        s, m, p = setup_point_pulse(
            Distributed(backend; hide_communication = widths), (nx, ny); boundaries)
        run_point_pulse(s, m, p)
        @test maximum(abs, p.receiver.U[1] - ref_bc.U[1]) <
              1e-12 * maximum(abs, ref_bc.U[1])
        @test maximum(abs, p.receiver.U[2] - ref_bc.U[2]) <
              1e-12 * maximum(abs, ref_bc.U[2])
    end
    @test_throws ArgumentError Distributed(backend; hide_communication = (16, 2))
    # mismatched number of widths and axes
    let (s, m, p) = setup_point_pulse(
            Distributed(backend; hide_communication = (16, 3, 3)), (nx, ny))
        @test_throws ArgumentError step!(s, m, p.grid, p.Δt, p.Δt)
    end
    # while a global grid is active, the plain backend instead of `Distributed(backend)` is
    # rejected as it would treat local cells as the whole domain
    @test_throws ArgumentError setup_point_pulse(backend, (nx, ny))
end

finalize_global_grid()
