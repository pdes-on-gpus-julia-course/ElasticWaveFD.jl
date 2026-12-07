# Two layers: a point pulse above a slanted interface between a slow and a fast layer, showing the
# reflected, transmitted and converted waves.
#   julia -t auto --project=scripts scripts/two_layers.jl          # CPU, all cores
include("backend.jl")
using ElasticWaveFD, CairoMakie, Printf

"""
    two_layers(nx = 256; lx = 8.0, ttot = 6.0, pulse = PointPulse(xs = -1.0, ys = 1.5, Aψ = 0.0),
               xr = 1.0, yr = -2.0, yi = -0.5, slope = 0.2, upper = (ρ = 1.0, vp = 1.0),
               lower = (ρ = 2.0, vp = 2.0), nvis = 10)

Run `pulse` in a medium of two Poisson solids (`vs = vp/√3`), `lower` below the interface
`y = yi + slope x` and `upper` above it, on an `nx × nx` grid up to `ttot`. Saves an animation of
the displacements and the seismograms at the receiver `(xr, yr)`, and prints the relative change
of the total energy. Returns the receiver and the energies.
"""
function two_layers(nx = 256; lx = 8.0, ttot = 6.0,
        pulse = PointPulse(xs = -1.0, ys = 1.5, Aψ = 0.0), xr = 1.0, yr = -2.0, yi = -0.5,
        slope = 0.2, upper = (ρ = 1.0, vp = 1.0), lower = (ρ = 2.0, vp = 2.0), nvis = 10)
    g = Grid(backend, nx; lx)
    (; dx, dy, xc, yc, xv, yv) = g

    # the medium as a function of the position; Homogeneous media are such functions
    up, low = Homogeneous(; upper...), Homogeneous(; lower...)
    medium = (x, y) -> y < yi + slope * x ? low(x, y) : up(x, y)
    m = Material(g, medium)

    Δt, nt = stable_time_step_size(g, max(upper.vp, lower.vp), ttot)
    s = State(backend, g.n...)
    set_initial!(s, g, initial_displacement(pulse))
    receiver = Receiver(g, xr, yr, nt)
    tr = LinRange(0, ttot, nt + 1)

    # figure: displacements with the interface, source and receiver; seismograms
    Ua = 0.3 * max(maximum(abs, Array(s.Ux)), maximum(abs, Array(s.Uy)))
    fig = Figure(size = (1000, 800))
    ax = (Axis(fig[1, 1][1, 1]; aspect = DataAspect(), title = "Ux"),
        Axis(fig[2, 1][1, 1]; aspect = DataAspect(), title = "Uy"),
        Axis(fig[1, 2]; title = "Ux at the receiver"),
        Axis(fig[2, 2]; title = "Uy at the receiver", xlabel = "t"))
    plt = (
        heatmap!(ax[1], xv, yc, Array(s.Ux); colormap = :vik, colorrange = (-Ua, Ua)),
        heatmap!(ax[2], xc, yv, Array(s.Uy); colormap = :vik, colorrange = (-Ua, Ua)),
        lines!(ax[3], tr, receiver.Ux),
        lines!(ax[4], tr, receiver.Uy))
    for i in 1:2
        lines!(ax[i], xv, yi .+ slope .* xv; color = :black, linestyle = :dash)
        scatter!(ax[i], [pulse.xs], [pulse.ys]; color = :black, marker = :star5)
        scatter!(ax[i], [xr], [yr]; color = :black, marker = :dtriangle)
        Colorbar(fig[i, 1][1, 2], plt[i])
        limits!(ax[i], -lx / 2, lx / 2, -lx / 2, lx / 2)
    end

    anim = VideoStream(fig)
    _dx, _dy = 1 / dx, 1 / dy
    E0 = energy(s, m, _dx, _dy).E
    simulate(backend, s, m, (receiver,), dx, dy, Δt, nt; nout = nvis,
        callback = (it, t) -> begin
            plt[1][3] = Array(s.Ux)
            plt[2][3] = Array(s.Uy)
            plt[3][2] = receiver.Ux
            plt[4][2] = receiver.Uy
            for i in 3:4
                autolimits!(ax[i])
                xlims!(ax[i], 0, ttot)
            end
            recordframe!(anim)
        end)
    E = energy(s, m, _dx, _dy).E

    @printf("nx = %d, nt = %d, Δt = %.3e\n", nx, nt, Δt)
    @printf("total energy: E₀ = %.6e, (E - E₀)/E₀ = %.3e at t = %.1f\n", E0, (E - E0) / E0,
        ttot)
    results_dir = joinpath(@__DIR__, "..", "results")
    mkpath(results_dir)
    save(joinpath(results_dir, "two_layers.mp4"), anim)
    return (; receiver, E0, E)
end

two_layers()
