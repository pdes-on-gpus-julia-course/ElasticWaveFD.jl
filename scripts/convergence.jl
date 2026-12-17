# Convergence: check the convergence of the numerical solution for different resolutions.
#   julia -t auto --project=scripts scripts/convergence.jl          # CPU, all cores
include("backend.jl")
using ElasticWaveFD, CairoMakie, Printf

nxs = [2^i for i in 5:10]
L2_errx = zeros(length(nxs))
L2_erry = zeros(length(nxs))
dxs = zeros(length(nxs))

@printf("%6s %8s %12s %8s %8s %12s %8s %8s\n",
    "nx", "dx", "err Ux", "ratio", "order", "err Uy", "ratio", "order")

for (i, nx) in enumerate(nxs)
    s, m, p = setup_point_pulse(backend, nx)
    r = run_point_pulse(s, m, p)
    L2_errx[i], L2_erry[i], dxs[i] = r.L2_err[1], r.L2_err[2], p.grid.d[1]
    if i == 1
        @printf("%6d %8.4f %12.3e %8s %8s %12.3e %8s %8s\n",
            nx, p.grid.d[1], r.L2_err[1], "-", "-", r.L2_err[2], "-", "-")
    else
        qx, qy = L2_errx[i - 1] / L2_errx[i], L2_erry[i - 1] / L2_erry[i]
        @printf("%6d %8.4f %12.3e %8.2f %8.2f %12.3e %8.2f %8.2f\n",
            nx, p.grid.d[1], r.L2_err[1], qx, log2(qx), r.L2_err[2], qy, log2(qy))
    end
end

fig = Figure(size = (600, 450))
ax = Axis(fig[1, 1]; xscale = log2, yscale = log2, xlabel = "Δx",
    ylabel = "relative L2 error", title = "Seismogram convergence")
scatterlines!(ax, dxs, L2_errx; label = "Ux (P wave)")
scatterlines!(ax, dxs, L2_erry; label = "Uy (S wave)")
lines!(ax, dxs, L2_errx[end] .* (dxs ./ dxs[end]) .^ 2; color = :black, linestyle = :dash,
    label = "O(Δx²)")
axislegend(ax; position = :rb)
isinteractive() && display(fig)
results_dir = joinpath(@__DIR__, "..", "results")
mkpath(results_dir)
save(joinpath(results_dir, "convergence.pdf"), fig)
