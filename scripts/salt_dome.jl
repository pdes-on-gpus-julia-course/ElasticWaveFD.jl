# Salt dome: a P source in sediments whose velocity increases with depth, above a dome of
# fast, light salt rising from a basement. The waves reflect off the dome's flanks, bend
# around it and leave a shadow below its crest, and the salt converts part of the P wave
# into S waves. The walls of the domain reflect too: the top one is like the surface, the
# others mark where the model ends.
#   julia -t auto --project=scripts scripts/salt_dome.jl          # CPU, all cores
include("backend.jl")
include("wavefield_panel.jl")
using Printf

# properties of a Poisson solid (vs = vp/√3); unlike Homogeneous it never throws, so the
# medium can call it with a velocity computed in a GPU kernel
poisson(ρ, vp) = (; ρ, K = 5ρ * vp^2 / 9, G = ρ * vp^2 / 3)

"""
    salt_dome(; nx = 640, ny = 448, lx = 20.0, ly = 14.0, ttot = 12.0, xs = -3.0, ys = 3.0,
              nvis = 10)

Sediments with `vp = 0.9` at the top increasing by `0.04` per unit depth, a salt dome
(`vp = 2.2`, `ρ = 0.9`) with its crest at `y = -0.5`, and a basement (`vp = 1.8`, `ρ = 1.6`)
below `y = -5`; a P source at `(xs, ys)`. Saves the P and S wavefield animation.
"""
function salt_dome(; nx = 640, ny = 448, lx = 20.0, ly = 14.0, ttot = 12.0, xs = -3.0,
        ys = 3.0, nvis = 10)
    g = Grid(backend, nx, ny; lx, ly)
    (; dx, dy) = g
    top = ly / 2
    medium = (x, y) -> if y < -5
        poisson(1.6, 1.8)
    elseif y < -5 + 4.5exp(-(x / 1.8)^2)
        poisson(0.9, 2.2)
    else
        poisson(1.0, 0.9 + 0.04 * (top - y))
    end
    m = Material(g, medium)

    Δt, nt = stable_time_step_size(g, 2.2, ttot)
    s = State(backend, g.n...)
    set_initial!(s, g, initial_displacement(PointPulse(; xs, ys, Aψ = 0.0)))

    fig = Figure(size = (1400, 560))
    title = Observable("t = 0.0")
    Label(fig[0, 1:2], title; fontsize = 20)
    A = 0.01 * p_amplitude(g, s)
    update = map(enumerate((:P, :S))) do (j, part)
        ax = Axis(fig[1, j]; aspect = DataAspect(), title = "$part part")
        u = wavefield_panel!(ax, g, medium, s; part, amplitude = A)
        scatter!(ax, [xs], [ys]; color = :black, marker = :star5)
        u
    end
    anim = VideoStream(fig)
    simulate(backend, s, m, (), dx, dy, Δt, nt; nout = nvis,
        callback = (it, t) -> begin
            foreach(u -> u(s), update)
            title[] = @sprintf("t = %.1f", t)
            recordframe!(anim)
        end)
    save(results_path("salt_dome.mp4"), anim)
    @printf("nx × ny = %d × %d, nt = %d\n", nx, ny, nt)
    return s
end

salt_dome()
