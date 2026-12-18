# Ocean bottom: a P source in water just above a soft seabed (shear velocity below the sound
# speed of water). Besides the sound wave and the head wave refracted along the seabed, a
# Scholte wave travels along the interface, slower than any body wave and decaying away from
# it. The record section along the seabed is compared with the theoretical speeds. The top
# wall is the sea surface, absorbing layers line the others; the run ends before the
# reflection off the sea surface reaches the seabed.
include("backend.jl")
include("helpers.jl")
using Printf

# Scholte speed of a fluid (ρf, vf) over a solid (ρs, α, β): root of the fluid-loaded
# Rayleigh function below min(vf, β)
function scholte_speed(ρf, vf, ρs, α, β)
    F(c) = (2 - c^2 / β^2)^2 - 4sqrt(1 - c^2 / α^2) * sqrt(1 - c^2 / β^2) +
           ρf / ρs * c^4 / β^4 * sqrt(1 - c^2 / α^2) / sqrt(1 - c^2 / vf^2)
    lo, hi = 0.0, min(vf, β) * (1 - 1e-12)
    for _ in 1:100
        c = (lo + hi) / 2
        F(c) < 0 ? (lo = c) : (hi = c)
    end
    return (lo + hi) / 2
end

"""
    ocean_bottom(; n = (768, 480), l = (24.0, 15.0), ttot = 9.0, yi = 2.5, hs = 0.2,
                 water = (ρ = 1.0, vp = 1.0), seabed = (ρ = 1.5, vp = 2.0, vs = 0.5),
                 offsets = 0.0:0.05:4.0, nvis = 8)

Water over a seabed whose interface is at `y = yi`, a P source `hs` above it at `x = 0`, and
receivers on the seabed at `offsets`. Saves the P and S wavefield animation and the record
section `Uy(offset, t)` with the sound, head and Scholte wave arrival times.
"""
function ocean_bottom(; n = (768, 480), l = (24.0, 15.0), ttot = 9.0, yi = 2.5,
        hs = 0.2, water = (ρ = 1.0, vp = 1.0), seabed = (ρ = 1.5, vp = 2.0, vs = 0.5),
        offsets = 0.0:0.05:4.0, nvis = 8)
    g = Grid(backend, n; l)
    dy = g.d[2]
    fluid, solid = Homogeneous(; water..., vs = 0.0), Homogeneous(; seabed...)
    medium = (x, y) -> y > yi ? fluid(x, y) : solid(x, y)
    m = Material(g, medium)

    vpmax = max(water.vp, seabed.vp)
    Δt, nt = stable_time_step_size(g, vpmax, ttot)
    b = Boundaries(; free_surface = true, absorbing = round(Int, 1.0 / minimum(g.d)))
    boundary = boundary_parameters(b, g, vpmax)
    s = State(g)
    set_initial!(s, g, initial_displacement(PointPulse(; xs = (0.0, yi + hs), Aψ = 0.0)))
    receivers = [Receiver(g, (x, yi + dy), nt) for x in offsets]
    tr = LinRange(0, ttot, nt + 1)

    fig = Figure(size = (1400, 560))
    title = Observable("t = 0.0")
    Label(fig[0, 1:2], title; fontsize = 20)
    # the Scholte wave is weak in ∇×U: a finer S scale shows it at the price of saturation
    A = map(f -> f * p_amplitude(g, s), (P = 0.02, S = 0.004))
    update = map(enumerate((:P, :S))) do (j, part)
        ax = Axis(fig[1, j]; aspect = DataAspect(), title = "$part part")
        u = wavefield_panel!(ax, g, medium, s; part, amplitude = A[part])
        limits!(ax, -8, 8, yi - 4, yi + 4)
        scatter!(ax, [0.0], [yi + hs]; color = :black, marker = :star5)
        lines!(ax, [offsets[1], offsets[end]], [yi, yi]; color = :black, linewidth = 1)
        u
    end
    anim = VideoStream(fig)
    simulate(s, m, g, receivers, Δt, nt; nout = nvis, boundary,
        callback = (it, t) -> begin
            foreach(u -> u(s), update)
            title[] = @sprintf("t = %.1f", t)
            recordframe!(anim)
        end)
    save(results_path("ocean_bottom.mp4"), anim)

    # record section with the arrival times
    c = scholte_speed(water.ρ, water.vp, seabed.ρ, seabed.vp, seabed.vs)
    θc = asin(water.vp / seabed.vp)
    xh = filter(x -> x ≥ hs * tan(θc), offsets)
    Uy = reduce(hcat, (r.U[2] for r in receivers))
    fs = Figure(size = (800, 700))
    ax = Axis(fs[1, 1]; title = "Uy on the seabed", xlabel = "offset", ylabel = "t",
        yreversed = true)
    Us = 0.3 * maximum(abs, Uy[tr .> 1, :])
    heatmap!(ax, offsets, tr, permutedims(Uy); colormap = :balance, colorrange = (-Us, Us))
    lines!(ax, offsets, hypot.(offsets, hs) ./ water.vp; label = "sound in water")
    lines!(ax, xh, xh ./ seabed.vp .+ hs * cos(θc) / water.vp; label = "head wave")
    lines!(ax, offsets, offsets ./ c; label = @sprintf("Scholte, c = %.3f", c))
    axislegend(ax; position = :rt)
    save(results_path("ocean_bottom_section.png"), fs)
    @printf("n = %s, nt = %d, Scholte speed %.4f\n", n, nt, c)
    return (; receivers, offsets, tr)
end

ocean_bottom()
