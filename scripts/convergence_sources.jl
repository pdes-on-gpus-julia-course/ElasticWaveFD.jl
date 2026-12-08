# Convergence for several point sources: once with the same receiver with sources from different directions
# and once with a different receiver per source. Every case runs until 2 timesteps before the first boundary reflection reaches the
# receiver, because the exact solution of the unbounded medium is only valid until then.
include("backend.jl")
using ElasticWaveFD, CairoMakie, Printf

t_end(src, rec) = ElasticWaveFD.first_reflection_time(src..., rec...) - 2.0

# receiver of the reference case
rec = (1.5, 0.0)
r = 1.8
fixed = [(name, src, rec)
         for (name, src) in (
    ("left", (rec[1] - r, 0.0)),
    ("below", (rec[1], -r)),
    ("diagonal", (rec[1] - r / sqrt(2), -r / sqrt(2))),
    ("generic", (rec[1] - r * cosd(30), -r * sind(30))))]
ttot_fixed = minimum(t_end(src, rec) for (_, src, rec) in fixed)

# a receiver per source, each case with its own end time
per_source = [
    ("horizontal", (-1.5, 0.0), (1.5, 0.0)),
    ("vertical", (0.0, -1.5), (0.0, 1.5)),
    ("diagonal", (-1.2, -1.2), (1.2, 1.2)),
    ("generic", (-1.3, 0.7), (1.6, -0.4))]

nxs = [2^i for i in 6:10]
dxs = 8 ./ nxs

"""
    convergence_table(name, src, rec, ttot) -> (err_x, err_y)

Run the case on all grids in `nxs`, print the errors with their ratios and return them.
"""
function convergence_table(name, src, rec, ttot)
    @printf("\n%s: source (%.2f, %.2f), receiver (%.2f, %.2f), ttot = %.2f\n",
        name, src..., rec..., ttot)
    @printf("%6s %12s %8s %12s %8s\n", "nx", "err Ux", "ratio", "err Uy", "ratio")
    ex, ey = zeros(length(nxs)), zeros(length(nxs))
    for (i, nx) in enumerate(nxs)
        e = run_point_pulse(backend, nx;
            pulse = PointPulse(; xs = src[1], ys = src[2]), xr = rec[1], yr = rec[2], ttot)
        ex[i], ey[i] = e.L2_errx, e.L2_erry
        qx = i == 1 ? "-" : @sprintf("%.2f", ex[i - 1] / ex[i])
        qy = i == 1 ? "-" : @sprintf("%.2f", ey[i - 1] / ey[i])
        @printf("%6d %12.3e %8s %12.3e %8s\n", nx, ex[i], qx, ey[i], qy)
    end
    return ex, ey
end

println("=== same receiver, sources from different directions")
res_fixed = [convergence_table(name, src, rec, ttot_fixed) for (name, src, rec) in fixed]
println("\n=== receiver per source")
res_per = [convergence_table(name, src, rec, t_end(src, rec))
           for (name, src, rec) in per_source]

# plotting the errors in one plot per case (individual receiver vs. fixed receiver)
fig = Figure(size = (1100, 450))
for (j, (title, cases, res)) in enumerate((("Same receiver", fixed, res_fixed),
    ("Receiver per source", per_source, res_per)))
    ax = Axis(fig[1, j]; xscale = log2, yscale = log10, xlabel = "Δx",
        ylabel = "relative L2 error", title)
    for (k, ((name, _, _), (ex, ey))) in enumerate(zip(cases, res))
        c = Makie.wong_colors()[k]
        scatterlines!(ax, dxs, ex; color = c, label = "$name, Ux")
        scatterlines!(ax, dxs, ey; color = c, linestyle = :dash, label = "$name, Uy")
    end
    lines!(ax, dxs, res[1][1][end] .* (dxs ./ dxs[end]) .^ 2; color = :black,
        linestyle = :dot, label = "O(Δx²)")
    axislegend(ax; position = :rb, labelsize = 10)
end
isinteractive() && display(fig)
results_dir = joinpath(@__DIR__, "..", "results")
mkpath(results_dir)
save(joinpath(results_dir, "convergence_sources.pdf"), fig)
