# Boundary conditions: the same point pulse with free-slip walls, with absorbing layers, and with
# a free surface on top plus absorbing layers. Shows Uy at one time and the total energy.
#   julia -t auto --project=scripts scripts/boundaries.jl          # CPU, all cores
include("backend.jl")
using ElasticWaveFD, CairoMakie, Printf

nx = 256
nb = 24           # width of the absorbing layers
ttot = 20.0
t_snap = 6.0      # the P wave has reached the walls, the Rayleigh wave travels along the top
nframes = 200     # about this many frames in the video
pulse = PointPulse(; xs = 0.0, ys = 2.5)

cases = (
    ("free slip", Boundaries()),
    ("absorbing layers", Boundaries(; absorbing = nb)),
    ("free surface + absorbing", Boundaries(; free_surface = true, absorbing = nb)))

runs = map(cases) do (name, boundaries)
    s, m, p = setup_point_pulse(backend, nx; pulse, ttot, boundaries)
    _dx, _dy = 1 ./ p.grid.d
    E0 = energy(s, m, _dx, _dy).E
    t, E = [0.0], [1.0]
    snap = Ref{Union{Nothing, Matrix{Float64}}}(nothing)
    # frames of Uy for the video, every nvis steps (a multiple of nout); Float32 to save memory
    nout = 5
    nvis = nout * max(1, p.nt ÷ (nout * nframes))
    tf, frames = [0.0], [Array{Float32}(Array(s.U[2]))]
    run_point_pulse(s,
        m,
        p;
        nout,
        callback = (it, ti) -> begin
            push!(t, ti)
            push!(E, energy(s, m, _dx, _dy).E / E0)
            isnothing(snap[]) && ti >= t_snap && (snap[] = Array(s.U[2]))
            if it % nvis == 0 || it == p.nt
                push!(tf, ti)
                push!(frames, Array{Float32}(Array(s.U[2])))
            end
        end)
    @printf("%-26s E/E₀ at t = %4.1f: %.2e\n", name, ttot, last(E))
    return (; name, boundaries, p, t, E, snap = snap[], tf, frames)
end

"""
    boundary_axis(pos, r, title) -> Axis

Axis at the figure position `pos` for the run `r`, with the source, the inner edge of the
absorbing layers (none along a free surface) and the free surface marked.
"""
function boundary_axis(pos, r, title)
    (lx, ly) = r.p.grid.l
    dx = r.p.grid.d[1]
    ax = Axis(pos; aspect = DataAspect(), title)
    scatter!(ax, [pulse.xs], [pulse.ys]; color = :black, marker = :star5)
    if r.boundaries.absorbing > 0
        w = r.boundaries.absorbing * dx
        top = r.boundaries.free_surface ? ly / 2 : ly / 2 - w
        lines!(ax, [-lx / 2 + w, lx / 2 - w, lx / 2 - w, -lx / 2 + w, -lx / 2 + w],
            [top, top, -ly / 2 + w, -ly / 2 + w, top]; color = :black, linestyle = :dash)
    end
    r.boundaries.free_surface &&
        text!(ax, 0, ly / 2; text = "free surface", align = (:center, :top), fontsize = 12)
    hidedecorations!(ax)
    return ax
end

"""
    energy_axis(pos) -> Axis

Axis at the figure position `pos` with the total energy of the three runs over time.
"""
function energy_axis(pos)
    axE = Axis(pos; xlabel = "t", ylabel = "E / E₀", yscale = log10, title = "total energy")
    for r in runs
        lines!(axE, r.t, r.E; label = r.name)
    end
    ylims!(axE, 1e-6, 2)
    axislegend(axE; position = :lb)
    return axE
end

results_dir = joinpath(@__DIR__, "..", "results")
mkpath(results_dir)
Ua = 0.5 * maximum(abs, first(runs).snap)

# figure: Uy at t_snap and the energy
fig = Figure(size = (1200, 780))
for (j, r) in enumerate(runs)
    ax = boundary_axis(fig[1, j], r, "$(r.name): Uy at t ≈ $t_snap")
    xc, yv = r.p.grid.c[1], r.p.grid.v[2]
    hm = heatmap!(ax, xc, yv, r.snap; colormap = :vik, colorrange = (-Ua, Ua))
    translate!(hm, 0, 0, -1)    # below the markers
end
energy_axis(fig[2, 1:3])
isinteractive() && display(fig)
save(joinpath(results_dir, "boundaries.pdf"), fig)

# video: Uy of the three runs side by side and a marker at the current time on the energy
k = Observable(1)
fig = Figure(size = (1200, 780))
for (j, r) in enumerate(runs)
    ax = boundary_axis(fig[1, j], r, r.name)
    xc, yv = r.p.grid.c[1], r.p.grid.v[2]
    hm = heatmap!(ax, xc, yv, @lift(r.frames[$k]); colormap = :vik, colorrange = (-Ua, Ua))
    translate!(hm, 0, 0, -1)
end
tf = first(runs).tf
Label(fig[0, 1:3], @lift(@sprintf("Uy at t = %5.2f", tf[$k])); fontsize = 18)
axE = energy_axis(fig[2, 1:3])
vlines!(axE, @lift([tf[$k]]); color = :black)
record(fig, joinpath(results_dir, "boundaries.mp4"), eachindex(tf); framerate = 20) do i
    k[] = i
end
