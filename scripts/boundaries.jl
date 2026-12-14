# Boundary conditions: the same point pulse with free-slip walls, with absorbing layers, and with
# a free surface on top plus absorbing layers. Shows Uy at one time and the total energy.
#   julia -t auto --project=scripts scripts/boundaries.jl          # CPU, all cores
include("backend.jl")
using ElasticWaveFD, CairoMakie, Printf

nx = 256
nb = 24           # width of the absorbing layers
ttot = 20.0
t_snap = 6.0      # the P wave has reached the walls, the Rayleigh wave travels along the top
pulse = PointPulse(; xs = 0.0, ys = 2.5)

cases = (
    ("free slip", Boundaries()),
    ("absorbing layers", Boundaries(; absorbing = nb)),
    ("free surface + absorbing", Boundaries(; free_surface = true, absorbing = nb)))

runs = map(cases) do (name, boundaries)
    s, m, p = setup_point_pulse(backend, nx; pulse, ttot, boundaries)
    _dx, _dy = 1 / p.grid.dx, 1 / p.grid.dy
    E0 = energy(s, m, _dx, _dy).E
    t, E = [0.0], [1.0]
    snap = Ref{Union{Nothing, Matrix{Float64}}}(nothing)
    run_point_pulse(s, m, p; nout = 5, callback = (it, ti) -> begin
        push!(t, ti)
        push!(E, energy(s, m, _dx, _dy).E / E0)
        isnothing(snap[]) && ti >= t_snap && (snap[] = Array(s.Uy))
    end)
    @printf("%-26s E/E₀ at t = %4.1f: %.2e\n", name, ttot, last(E))
    return (; name, boundaries, p, t, E, snap = snap[])
end

Ua = 0.5 * maximum(abs, first(runs).snap)
fig = Figure(size = (1200, 780))
for (j, r) in enumerate(runs)
    (; xc, yv, lx, ly, dx) = r.p.grid
    ax = Axis(fig[1, j]; aspect = DataAspect(), title = "$(r.name): Uy at t ≈ $t_snap")
    heatmap!(ax, xc, yv, r.snap; colormap = :vik, colorrange = (-Ua, Ua))
    scatter!(ax, [pulse.xs], [pulse.ys]; color = :black, marker = :star5)
    # inner edge of the absorbing layers (none along a free surface)
    if r.boundaries.absorbing > 0
        w = r.boundaries.absorbing * dx
        top = r.boundaries.free_surface ? ly / 2 : ly / 2 - w
        lines!(ax, [-lx / 2 + w, lx / 2 - w, lx / 2 - w, -lx / 2 + w, -lx / 2 + w],
            [top, top, -ly / 2 + w, -ly / 2 + w, top]; color = :black, linestyle = :dash)
    end
    r.boundaries.free_surface &&
        text!(ax, 0, ly / 2; text = "free surface", align = (:center, :top), fontsize = 12)
    hidedecorations!(ax)
end
axE = Axis(fig[2, 1:3]; xlabel = "t", ylabel = "E / E₀", yscale = log10,
    title = "total energy")
for r in runs
    lines!(axE, r.t, r.E; label = r.name)
end
ylims!(axE, 1e-6, 2)
axislegend(axE; position = :lb)
isinteractive() && display(fig)
results_dir = joinpath(@__DIR__, "..", "results")
mkpath(results_dir)
save(joinpath(results_dir, "boundaries.pdf"), fig)
