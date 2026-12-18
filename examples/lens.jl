# Acoustic lens: a P wave from a distant point source crosses a slow circular inclusion. The
# part of the front that passes through the inclusion is delayed most at its centre, so the
# front bends inwards and focuses behind it, while the inclusion's boundary converts part of
# the P wave into S waves. Absorbing layers along the walls let the waves leave the domain.
include("backend.jl")
include("helpers.jl")
using Printf

"""
    lens(; n = (640, 384), l = (20.0, 12.0), ttot = 14.0, xs = -8.0, xl = -2.0,
         R = 1.5, host = (ρ = 1.0, vp = 1.0), inclusion = (ρ = 1.0, vp = 0.6), nvis = 10)

A P source at `(xs, 0)` and a circular inclusion of radius `R` centred at `(xl, 0)`, both
Poisson solids. Saves the P and S wavefield animation.
"""
function lens(;
        n = (640, 384), l = (20.0, 12.0), ttot = 14.0, xs = -8.0, xl = -2.0,
        R = 1.5, host = (ρ = 1.0, vp = 1.0), inclusion = (ρ = 1.0, vp = 0.6), nvis = 10)
    g = Grid(backend, n; l)
    inside, outside = Homogeneous(; inclusion...), Homogeneous(; host...)
    medium = (x, y) -> hypot(x - xl, y) < R ? inside(x, y) : outside(x, y)
    m = Material(g, medium)

    vpmax = max(host.vp, inclusion.vp)
    Δt, nt = stable_time_step_size(g, vpmax, ttot)
    b = Boundaries(; absorbing = round(Int, 1.0 / minimum(g.d)))
    boundary = boundary_parameters(b, g, vpmax)
    s = State(g)
    set_initial!(s, g, initial_displacement(PointPulse(; xs = (xs, 0.0), Aψ = 0.0)))

    fig = Figure(size = (1400, 520))
    title = Observable("t = 0.0")
    Label(fig[0, 1:2], title; fontsize = 20)
    A = 0.01 * p_amplitude(g, s)
    update = map(enumerate((:P, :S))) do (j, part)
        ax = Axis(fig[1, j]; aspect = DataAspect(), title = "$part part")
        u = wavefield_panel!(ax, g, medium, s; part, amplitude = A)
        scatter!(ax, [xs], [0.0]; color = :black, marker = :star5)
        u
    end
    anim = VideoStream(fig)
    simulate(s, m, g, (), Δt, nt; nout = nvis, boundary,
        callback = (it, t) -> begin
            foreach(u -> u(s), update)
            title[] = @sprintf("t = %.1f", t)
            recordframe!(anim)
        end)
    save(results_path("lens.mp4"), anim)
    @printf("n = %s, nt = %d\n", n, nt)
    return s
end

lens()
