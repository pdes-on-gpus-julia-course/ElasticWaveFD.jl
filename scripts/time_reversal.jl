# Time reversal: a P pulse scatters in a random medium into a coda of P and S waves.
# Reversing the velocities and running on for the same time sends every wave back the way it
# came, and the coda refocuses into the initial pulse. The staggered leapfrog scheme is
# exactly reversible, so the pulse returns up to round-off. The run ends before the front
# reaches the walls (not needed for the reversal, but it keeps the picture about scattering).
#   julia -t auto --project=scripts scripts/time_reversal.jl          # CPU, all cores
include("backend.jl")
include("wavefield_panel.jl")
using LinearAlgebra, Printf, Random

# random medium: vp = v0 (1 + σ f) with f a Gaussian random field of unit variance and
# correlation exp(-r²/a²), as a sum of `n` random Fourier modes held in a tuple, so that the
# medium is a closure over plain values that a GPU kernel can evaluate too
function random_medium(; v0 = 1.0, σ = 0.15, a = 0.4, n = 128, seed = 1)
    rng = Xoshiro(seed)
    modes = ntuple(_ -> (sqrt(2) / a * randn(rng), sqrt(2) / a * randn(rng),
            2π * rand(rng)), n)
    f(x, y) = sqrt(2 / n) * sum(m -> cos(m[1] * x + m[2] * y + m[3]), modes)
    return (x, y) -> (vp = v0 * (1 + σ * f(x, y)); (; ρ = 1.0, K = 5vp^2 / 9, G = vp^2 / 3))
end

"""
    time_reversal(; nx = 512, ny = 512, lx = 16.0, ly = 16.0, T = 6.0, nvis = 8)

A P pulse at the centre of a random medium runs for `T`, then the velocities are reversed
and it runs for `T` again. Saves the P and S wavefield animation and prints the relative
difference between the final and the initial displacement.
"""
function time_reversal(; nx = 512, ny = 512, lx = 16.0, ly = 16.0, T = 6.0, nvis = 8)
    g = Grid(backend, nx, ny; lx, ly)
    (; dx, dy, xc, yc) = g
    medium = random_medium()
    m = Material(g, medium)
    vmax = maximum(p -> sqrt((p.K + 4p.G / 3) / p.ρ), medium.(xc, yc'))
    Δt, nt = stable_time_step_size(g, vmax, T)

    s = State(backend, g.n...)
    set_initial!(s, g, initial_displacement(PointPulse(; xs = 0.0, ys = 0.0, Aψ = 0.0)))
    U0 = (Array(s.Ux), Array(s.Uy))

    fig = Figure(size = (1400, 700))
    title = Observable("forward, t = 0.0")
    Label(fig[0, 1:2], title; fontsize = 20)
    A = 0.02 * p_amplitude(g, s)
    update = map(enumerate((:P, :S))) do (j, part)
        ax = Axis(fig[1, j]; aspect = DataAspect(), title = "$part part")
        wavefield_panel!(ax, g, medium, s; part, amplitude = A)
    end
    anim = VideoStream(fig)
    frame(label, t) = begin
        foreach(u -> u(s), update)
        title[] = @sprintf("%s, t = %.1f", label, t)
        recordframe!(anim)
    end

    # forward: the velocities start at rest and live half a step behind U, so the first
    # step advances them by half a step
    frame("forward", 0.0)
    for it in 1:nt
        step!(backend, s, m, dx, dy, Δt, it == 1 ? Δt / 2 : Δt)
        it % nvis == 0 && frame("forward", it * Δt)
    end
    # reverse: negate the velocities; a first step that leaves them unchanged takes U back
    # one time level, then the steps retrace the forward run
    s.Vx .*= -1
    s.Vy .*= -1
    for it in 1:nt
        step!(backend, s, m, dx, dy, Δt, it == 1 ? 0.0 : Δt)
        it % nvis == 0 && frame("reversed", (nt - it) * Δt)
    end
    for _ in 1:24  # hold the refocused pulse for a second
        frame("reversed", 0.0)
    end
    save(results_path("time_reversal.mp4"), anim)

    err = hypot(norm(Array(s.Ux) - U0[1]), norm(Array(s.Uy) - U0[2])) /
          hypot(norm(U0[1]), norm(U0[2]))
    @printf("nx × ny = %d × %d, nt = %d each way\n", nx, ny, nt)
    @printf("after reversal: ‖U - U₀‖/‖U₀‖ = %.2e\n", err)
    return s
end

time_reversal()
