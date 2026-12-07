# Weak scaling: time per step and T_eff per process for a fixed local grid of nx × nx cells,
# for several hide_communication widths and without; appends to results/weak_scaling.csv.
#   mpiexecjl -n 4 julia --project=scripts scripts/weak_scaling.jl                   # CPU
#   srun -N 1 -n 4 julia --project=scripts scripts/weak_scaling.jl                   # Daint, see docs
include("backend.jl")
using ElasticWaveFD, ImplicitGlobalGrid, MPI, Printf

nx = 8194   # local cells per dimension, incl. overlap
nt = 200    # timed steps
nwarm = 10

# Slurm gives each process its own GPU (--gpus-per-task=1, see docs/src/daint.md)
me, dims, nprocs, _, comm = init_global_grid(nx, nx, 1; select_device = false, quiet = true)

"""
    time_per_step(backend, nx, nt, nwarm, comm) -> (t_it, t_min)

Time per step of the slowest process, as all wait for it in the next halo exchange, and of
the fastest. Timed by hand: with @belapsed each process picks its own number of samples, and
the halo exchange of one that stops early never completes.
"""
function time_per_step(backend, nx, nt, nwarm, comm)
    s, m, p = setup_point_pulse(backend, nx)
    (; dx, dy) = p.grid
    for _ in 1:nwarm
        step!(backend, s, m, dx, dy, p.Δt, p.Δt)
    end
    MPI.Barrier(comm)
    t = @elapsed for _ in 1:nt
        step!(backend, s, m, dx, dy, p.Δt, p.Δt)
    end
    return MPI.Allreduce(t, max, comm) / nt, MPI.Allreduce(t, min, comm) / nt
end

A_eff = (2 * 4 + 5) * nx^2 * sizeof(Float64) / 1e9 # [GB] per process and step
results_dir = joinpath(@__DIR__, "..", "results")
file = joinpath(results_dir, "weak_scaling.csv")
if me == 0
    @printf("%s, %d processes (%d × %d), %d × %d local cells, %d steps\n",
        backend_name, nprocs, dims[1], dims[2], nx, nx, nt)
    @printf("%-20s %12s %12s %14s\n", "hide_communication", "t_it [ms]", "t_min [ms]",
        "T_eff [GB/s]")
    mkpath(results_dir)
    isfile(file) || write(file, "backend,nprocs,nx,hide_communication,t_it,t_min,T_eff\n")
end
for widths in ((8, 3), (16, 3), (32, 3), nothing)
    t_it, t_min = time_per_step(Distributed(backend; hide_communication = widths), nx, nt,
        nwarm, comm)
    if me == 0
        mode = isnothing(widths) ? "off" : string(widths)
        @printf("%-20s %12.3f %12.3f %14.2f\n", mode, 1e3 * t_it, 1e3 * t_min, A_eff / t_it)
        row = (backend_name, nprocs, nx, "\"$mode\"", t_it, t_min, A_eff / t_it)
        open(io -> println(io, join(row, ",")), file, "a")
    end
end

finalize_global_grid()
