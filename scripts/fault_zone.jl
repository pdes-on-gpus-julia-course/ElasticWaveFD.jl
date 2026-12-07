# Fault-zone waveguide: a source inside a vertical strip of damaged, slower rock. The body
# waves spread into the host rock, but the waves reflected critically at both walls of the
# strip stay trapped and travel along it as a long, dispersive wave train. The record
# section across the fault shows the train confined to the strip. The run ends before the
# first reflection off the domain walls reaches the fault.
#   julia -t auto --project=scripts scripts/fault_zone.jl          # CPU, all cores
include("backend.jl")
include("wavefield_panel.jl")
using Printf

"""
    fault_zone(; nx = 512, ny = 768, lx = 16.0, ly = 24.0, ttot = 9.0, w = 1.0,
               host = (ρ = 1.0, vp = √3), fault = (ρ = 0.9, vp = √3 / 2), yr = 3.0,
               offsets = -4.0:0.05:4.0, nvis = 8)

A fault zone of width `w` along `x = 0` between the Poisson solids `fault` and `host`, a
source of P and S waves at its centre and a line of receivers across it at `y = yr`. Saves
the P and S wavefield animation and the record section `Ux(x, t)` across the fault.
"""
function fault_zone(; nx = 512, ny = 768, lx = 16.0, ly = 24.0, ttot = 9.0, w = 1.0,
        host = (ρ = 1.0, vp = √3), fault = (ρ = 0.9, vp = √3 / 2), yr = 3.0,
        offsets = -4.0:0.05:4.0, nvis = 8)
    g = Grid(backend, nx, ny; lx, ly)
    (; dx, dy) = g
    inside, outside = Homogeneous(; fault...), Homogeneous(; host...)
    medium = (x, y) -> abs(x) < w / 2 ? inside(x, y) : outside(x, y)
    m = Material(g, medium)

    Δt, nt = stable_time_step_size(g, max(host.vp, fault.vp), ttot)
    s = State(backend, g.n...)
    set_initial!(s, g, initial_displacement(PointPulse(; xs = 0.0, ys = 0.0)))
    receivers = [Receiver(g, x, yr, nt) for x in offsets]
    tr = LinRange(0, ttot, nt + 1)

    fig = Figure(size = (1000, 820))
    title = Observable("t = 0.0")
    Label(fig[0, 1:2], title; fontsize = 20)
    A = 0.02 * p_amplitude(g, s)
    update = map(enumerate((:P, :S))) do (j, part)
        ax = Axis(fig[1, j]; aspect = DataAspect(), title = "$part part")
        u = wavefield_panel!(ax, g, medium, s; part, amplitude = A)
        scatter!(ax, [0.0], [0.0]; color = :black, marker = :star5)
        lines!(ax, [offsets[1], offsets[end]], [yr, yr]; color = :black, linewidth = 2)
        u
    end
    anim = VideoStream(fig)
    simulate(backend, s, m, receivers, dx, dy, Δt, nt; nout = nvis,
        callback = (it, t) -> begin
            foreach(u -> u(s), update)
            title[] = @sprintf("t = %.1f", t)
            recordframe!(anim)
        end)
    save(results_path("fault_zone.mp4"), anim)

    Ux = reduce(hcat, (r.Ux for r in receivers))
    fs = Figure(size = (800, 700))
    ax = Axis(fs[1, 1]; title = @sprintf("Ux across the fault at y = %.1f", yr),
        xlabel = "x", ylabel = "t", yreversed = true)
    Us = 0.5 * maximum(abs, Ux)
    heatmap!(ax, offsets, tr, permutedims(Ux); colormap = :balance, colorrange = (-Us, Us))
    vlines!(ax, [-w / 2, w / 2]; color = :black, linestyle = :dash)
    save(results_path("fault_zone_section.png"), fs)
    @printf("nx × ny = %d × %d, nt = %d\n", nx, ny, nt)
    return (; receivers, offsets, tr)
end

fault_zone()
