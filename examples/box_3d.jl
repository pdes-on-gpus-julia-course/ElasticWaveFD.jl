# Explosion in a box: a P pulse in a homogeneous cube whose free-slip walls reflect it back
# and forth. A free-slip wall reflects like a mirror: the reflected wave is the one a copy of
# the source behind the wall would send. Summing the free-space pulse over all these copies
# (images of images, through several walls) gives the exact solution; the seismograms along
# a line through the source are compared with it through several reflections, three of them
# shown. The animation shows the divergence (the P wave) on the three planes through the
# source, each drawn on the back wall it faces and tied to the source by a dashed line.
include("backend.jl")
include("helpers.jl")
using Printf

# mirror images of the source in the free-slip walls x = ±l/2: a = m l + (-1)^m xs along each
# axis, for |m| ≤ M
function images(xs, l, M)
    a(m, x, L) = m * L + (-1)^m * x
    return vec([map(a, m, xs, l) for m in Iterators.product(ntuple(_ -> (-M):M, 3)...)])
end

# exact displacement at `x`, `t` of a pure P pulse summed over the sources at `xi`
function U_sum(pulse, xi, vp, vs, x, t)
    U(a) = U_exact(
        PointPulse(; xs = a, pulse.ε, pulse.Aφ, Aψ = (0.0, 0.0, 0.0)), vp, vs, x, t)
    return mapreduce(U, (u, v) -> u .+ v, xi)
end

# relative L2 difference of the displacements `a` from `b`
function rel(a, b)
    return sqrt(sum(((u, v),) -> sum(abs2, u .- v), zip(a, b)) / sum(v -> sum(abs2, v), b))
end

"""
    box_3d(; n = (128, 128, 128), l = (6.0, 6.0, 6.0), ttot = 9.0, xs = (0.9, 0.6, 0.4),
           ε = 0.45, M = 3, nvis = 3)

P pulse of width `ε` at `xs` in a homogeneous box of size `l` with free-slip walls on a grid of
`n` cells up to `ttot`, with receivers on the line through the source along x. Saves the animation
of the divergence on the planes through the source and three seismograms, and prints the
error of the seismograms against the image-source solution with `|m| ≤ M` images per axis.
"""
function box_3d(; n = (128, 128, 128), l = (6.0, 6.0, 6.0), ttot = 9.0,
        xs = (0.9, 0.6, 0.4), ε = 0.45, M = 3, nvis = 3)
    g = Grid(backend, n; l)
    vp, vs = 1.0, 1 / sqrt(3)
    m = Material(g, Homogeneous(; vp, vs))
    Δt, nt = stable_time_step_size(g, vp, ttot)
    pulse = PointPulse(; xs, ε, Aψ = (0.0, 0.0, 0.0))
    s = State(g)
    set_initial!(s, g, initial_displacement(pulse))
    offsets = range(-l[1] / 2 + 0.1, l[1] / 2 - 0.1; length = 30)
    receivers = [Receiver(g, (x, xs[2], xs[3]), nt) for x in offsets]
    tr = (0:nt) .* Δt
    # exact displacements [receiver, time]: in the box, and without walls
    exact(xi) = [U_sum(pulse, xi, vp, vs, r.x, t) for r in receivers, t in tr]
    Ue = exact(images(xs, l, M))

    # the planes through the source, each drawn on the back wall it faces
    (xc, yc, zc), h = g.c, l ./ 2
    i = map((c, x) -> argmin(abs.(c .- x)), g.c, xs)
    planes() = (
        D = divergence(Array.(s.U), g.d); (D[i[1], :, :], D[:, i[2], :], D[:, :, i[3]]))
    P = planes()
    # the amplitude decays as 1/r: saturate the first frames to keep the later ones visible
    A = 0.02 * maximum(p -> maximum(abs, p), P)

    fig = Figure(size = (1400, 700))
    title = Observable("t = 0.0")
    Label(fig[0, 1:2], title; fontsize = 20)
    # seen from the side x, y, z > 0, the back walls are x, y, z = -h
    ax = Axis3(fig[1, 1]; aspect = :data, azimuth = 0.3π, elevation = 0.15π,
        xticks = -2:2:2, yticks = -2:2:2, zticks = -2:2:2,
        title = "∇·U on the planes through the source ★, drawn on the back walls")
    style = (; colormap = :balance, colorrange = (-A, A))
    hm = (heatmap!(ax, yc, zc, P[1]; transformation = (:yz, -h[1]), style...),
        heatmap!(ax, xc, zc, P[2]; transformation = (:xz, -h[2]), style...),
        heatmap!(ax, xc, yc, P[3]; transformation = (:xy, -h[3]), style...))
    for p in ((-h[1], xs[2], xs[3]), (xs[1], -h[2], xs[3]), (xs[1], xs[2], -h[3]))
        lines!(ax, [Point3f(xs), Point3f(p)]; color = :black, linestyle = :dash)
        scatter!(ax, [Point3f(p)]; color = :black, marker = :star5, markersize = 12)
    end
    scatter!(ax, [Point3f(xs)]; color = :black, strokecolor = :white, strokewidth = 1.5,
        marker = :star5, markersize = 24)
    limits!(ax, -h[1], h[1], -h[2], h[2], -h[3], h[3])
    Colorbar(fig[1, 1][1, 2], hm[3]; label = "∇·U")

    # Ux at three receivers: near the source, across it and at the far wall; the numerical
    # seismogram (black) is drawn as it is recorded over the exact solution (red)
    picks = [argmin(abs.(offsets .- x)) for x in (xs[1] + 0.6, -xs[1], -h[1] + 0.2)]
    lines!(ax, [Point3f(x, xs[2], xs[3]) for x in (offsets[1], offsets[end])];
        color = :black, linewidth = 1)  # the line of receivers
    scatter!(ax, [Point3f(receivers[j].x) for j in picks]; color = :white,
        strokecolor = :black, strokewidth = 1.5, marker = :dtriangle, markersize = 14)
    right = fig[1, 2] = GridLayout()
    numerical = map(enumerate(picks)) do (k, j)
        r = receivers[j]
        axk = Axis(right[k, 1]; ylabel = "Ux", xlabel = k == length(picks) ? "t" : "",
            title = @sprintf("receiver at x = %.1f", r.x[1]))
        lines!(axk, tr, first.(Ue[j, :]); color = :red, linestyle = :dash,
            label = "exact (mirror sources)")
        num = lines!(axk, tr, fill(NaN, length(tr)); color = :black, label = "numerical")
        xlims!(axk, 0, ttot)
        k == 1 && axislegend(axk; position = :rt)
        num
    end
    recorded(r, t) = ifelse.(tr .<= t, r.U[1], NaN)

    anim = VideoStream(fig)
    simulate(s, m, g, receivers, Δt, nt; nout = nvis,
        callback = (it, t) -> begin
            foreach((hmk, p) -> hmk[3] = p, hm, planes())
            foreach((num, j) -> num[2] = recorded(receivers[j], t), numerical, picks)
            title[] = @sprintf("t = %.1f", t)
            recordframe!(anim)
        end)

    Un = [getindex.(r.U, it) for r in receivers, it in eachindex(tr)]
    err = rel(Un, Ue)
    err_free = rel(Un, exact([xs]))
    trunc = rel(Ue, exact(images(xs, l, M + 1)))
    @printf("n = %s, nt = %d, Δt = %.3e\n", n, nt, Δt)
    @printf("seismograms, relative L2 error up to t = %.1f\n", ttot)
    @printf("  against the exact solution, |m| ≤ %d: %.3e\n", M, err)
    @printf("  against free space (no walls):       %.3e\n", err_free)
    @printf("  image truncation (M vs M + 1):       %.3e\n", trunc)
    for j in picks
        @printf("  receiver at x = %4.1f:                %.3e\n", receivers[j].x[1],
            rel(Un[j, :], Ue[j, :]))
    end
    save(results_path("box_3d.mp4"), anim)
    save(results_path("box_3d.png"), fig)
    return (; err, err_free, trunc)
end

box_3d()
