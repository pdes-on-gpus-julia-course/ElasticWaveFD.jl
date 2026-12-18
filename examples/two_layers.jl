# Two layers: a point pulse above a slanted interface between a slow and a fast layer, showing the
# reflected, transmitted and converted waves.
include("backend.jl")
include("helpers.jl")
using Printf

"""
    two_layers(; n = (256, 256), l = (8.0, 8.0), ttot = 6.0,
               pulse = PointPulse(xs = (-1.0, 1.5), Aψ = 0.0), xr = (1.0, -2.0), yi = -0.5,
               slope = 0.2, upper = (ρ = 1.0, vp = 1.0), lower = (ρ = 2.0, vp = 2.0), nvis = 10)

Run `pulse` in a medium of two Poisson solids (`vs = vp/√3`), `lower` below the interface
`y = yi + slope x` and `upper` above it, on a grid of `n` cells up to `ttot`. Saves an animation of
the displacements and the seismograms at the receiver `xr`, and prints the fraction of the
total energy left in the domain; absorbing layers line the walls. Returns the receiver and the
energies.
"""
function two_layers(; n = (256, 256), l = (8.0, 8.0), ttot = 6.0,
        pulse = PointPulse(xs = (-1.0, 1.5), Aψ = 0.0), xr = (1.0, -2.0), yi = -0.5,
        slope = 0.2, upper = (ρ = 1.0, vp = 1.0), lower = (ρ = 2.0, vp = 2.0), nvis = 10)
    g = Grid(backend, n; l)
    (xc, yc), (xv, yv) = g.c, g.v

    # the medium as a function of the position; Homogeneous media are such functions
    up, low = Homogeneous(; upper...), Homogeneous(; lower...)
    medium = (x, y) -> y < yi + slope * x ? low(x, y) : up(x, y)
    m = Material(g, medium)

    vpmax = max(upper.vp, lower.vp)
    Δt, nt = stable_time_step_size(g, vpmax, ttot)
    b = Boundaries(; absorbing = round(Int, 1.0 / minimum(g.d)))
    boundary = boundary_parameters(b, g, vpmax)
    s = State(g)
    set_initial!(s, g, initial_displacement(pulse))
    receiver = Receiver(g, xr, nt)
    tr = LinRange(0, ttot, nt + 1)

    # figure: displacements with the interface, source and receiver; seismograms
    Ua = 0.3 * max(maximum(abs, Array(s.U[1])), maximum(abs, Array(s.U[2])))
    fig = Figure(size = (1000, 800))
    ax = (Axis(fig[1, 1][1, 1]; aspect = DataAspect(), title = "Ux"),
        Axis(fig[2, 1][1, 1]; aspect = DataAspect(), title = "Uy"),
        Axis(fig[1, 2]; title = "Ux at the receiver"),
        Axis(fig[2, 2]; title = "Uy at the receiver", xlabel = "t"))
    plt = (
        heatmap!(ax[1], xv, yc, Array(s.U[1]); colormap = :vik, colorrange = (-Ua, Ua)),
        heatmap!(ax[2], xc, yv, Array(s.U[2]); colormap = :vik, colorrange = (-Ua, Ua)),
        lines!(ax[3], tr, receiver.U[1]),
        lines!(ax[4], tr, receiver.U[2]))
    for i in 1:2
        lines!(ax[i], xv, yi .+ slope .* xv; color = :black, linestyle = :dash)
        scatter!(ax[i], [pulse.xs[1]], [pulse.xs[2]]; color = :black, marker = :star5)
        scatter!(ax[i], [Point2f(xr)]; color = :black, marker = :dtriangle)
        Colorbar(fig[i, 1][1, 2], plt[i])
        limits!(ax[i], -l[1] / 2, l[1] / 2, -l[2] / 2, l[2] / 2)
    end

    anim = VideoStream(fig)
    E0 = energy(s, m, g).E
    simulate(s, m, g, (receiver,), Δt, nt; nout = nvis, boundary,
        callback = (it, t) -> begin
            plt[1][3] = Array(s.U[1])
            plt[2][3] = Array(s.U[2])
            plt[3][2] = receiver.U[1]
            plt[4][2] = receiver.U[2]
            for i in 3:4
                autolimits!(ax[i])
                xlims!(ax[i], 0, ttot)
            end
            recordframe!(anim)
        end)
    E = energy(s, m, g).E

    @printf("n = %s, nt = %d, Δt = %.3e\n", n, nt, Δt)
    @printf("total energy: E₀ = %.6e, left E/E₀ = %.3e at t = %.1f\n", E0, E / E0, ttot)
    save(results_path("two_layers.mp4"), anim)
    return (; receiver, E0, E)
end

two_layers()
