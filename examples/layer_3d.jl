# Layer over a half-space: an explosion buried in a stiff half-space below a soft surface
# layer, after the LOH.1 benchmark geometry (scaled, with an explosion for its double couple).
# The P and S waves refract into the slow layer, reverberate between the free surface and the
# interface and turn into surface waves that carry most of the shaking away from the
# epicentre. The top wall is the free surface, absorbing layers line the others. The
# animation shows a cut-away block, Uz on the surface and on the vertical plane through the
# source, with seismograms at three surface receivers; a second figure maps the peak ground
# velocity.
include("backend.jl")
include("helpers.jl")
using Printf

"""
    layer_3d(; n = (240, 240, 96), l = (15.0, 15.0, 6.0), ttot = 9.0, depth = 2.0,
             thickness = 1.0, layer = (ρ = 1.0, vp = 1.0, vs = 0.5),
             halfspace = (ρ = 1.04, vp = 1.5, vs = 0.87), ε = 0.4, offsets = (1.0, 2.5, 4.0),
             nvis = 4)

A P pulse of width `ε` at `depth` below the centre of the surface, in a `halfspace` under a
`layer` of `thickness`, on a grid of `n` cells up to `ttot`. Receivers on the surface at
`offsets` along x. Saves the animation and the peak ground velocity map, and prints the
fraction of the energy left in the domain.
"""
function layer_3d(; n = (240, 240, 96), l = (15.0, 15.0, 6.0), ttot = 9.0, depth = 2.0,
        thickness = 1.0, layer = (ρ = 1.0, vp = 1.0, vs = 0.5),
        halfspace = (ρ = 1.04, vp = 1.5, vs = 0.87), ε = 0.4, offsets = (1.0, 2.5, 4.0),
        nvis = 4)
    g = Grid(backend, n; l)
    (xc, yc, _), (_, _, zv) = g.c, g.v
    top = zv[end]
    zi, zs = top - thickness, top - depth
    soft, stiff = Homogeneous(; layer...), Homogeneous(; halfspace...)
    medium = (x, y, z) -> z > zi ? soft(x, y, z) : stiff(x, y, z)
    m = Material(g, medium)

    vpmax = max(layer.vp, halfspace.vp)
    Δt, nt = stable_time_step_size(g, vpmax, ttot)
    wall = 1.5  # width of the absorbing layers
    b = Boundaries(; free_surface = true, absorbing = round(Int, wall / minimum(g.d)))
    boundary = boundary_parameters(b, g, vpmax)
    s = State(g)
    set_initial!(s, g, initial_displacement(PointPulse(; xs = (0.0, 0.0, zs), ε,
        Aψ = (0.0, 0.0, 0.0))))
    receivers = [Receiver(g, (x, 0.0, top), nt) for x in offsets]
    tr = LinRange(0, ttot, nt + 1)
    E0 = energy(s, m, g).E

    # a cut-away block, seen from the front: Uz on the surface behind the plane y = 0 through
    # the source, on that plane and on the side face, on a square-root scale so that the surface
    # waves stay visible as they spread; the block leaves out the absorbing layers
    xin, zbot = l[1] / 2 - wall, zv[1] + wall
    ix, iy, iz = findall(abs.(xc) .<= xin), findall(0 .<= yc .<= xin), findall(zv .>= zbot)
    j0 = argmin(abs.(yc))
    A = 0.2 * maximum(abs, Array(s.U[3]))
    compress(u) = sign.(u) .* sqrt.(min.(abs.(u) ./ A, 1))
    surface() = compress(Array(s.U[3][ix, iy, end]))
    section() = compress(Array(s.U[3][ix, j0, iz]))
    side() = compress(Array(s.U[3][ix[end], iy, iz]))
    style = (; colormap = :balance, colorrange = (-1, 1))

    fig = Figure(size = (1500, 700))
    title = Observable("t = 0.0")
    Label(fig[0, 1:2], title; fontsize = 20)
    ax = Axis3(fig[1, 1]; aspect = :data, azimuth = 1.6π, elevation = 0.18π,
        yticks = 0:2:(xin - 1),
        title = "Uz on the surface and on the vertical plane through the source")
    hs = heatmap!(ax, xc[ix], yc[iy], surface(); transformation = (:xy, top), style...)
    hv = heatmap!(ax, xc[ix], zv[iz], section(); transformation = (:xz, 0.0), style...)
    hx = heatmap!(ax, yc[iy], zv[iz], side(); transformation = (:yz, xc[ix[end]]), style...)
    # edges of the block and the interface on its cut and side faces
    corners = [(x, y) for (x, y) in ((-xin, 0), (xin, 0), (xin, xin), (-xin, xin))]
    for (x, y) in corners[2:3]
        lines!(ax, [Point3f(x, y, zbot), Point3f(x, y, top)]; color = :black, linewidth = 1)
    end
    for z in (zbot, top)
        lines!(ax, [Point3f(x, y, z) for (x, y) in corners[1:3]]; color = :black,
            linewidth = 1)
    end
    lines!(ax, [Point3f(x, y, zi) for (x, y) in corners[1:3]]; color = :black,
        linestyle = :dash)
    text!(ax, Point3f(-xin + 0.3, 0, (top + zi) / 2); text = "soft layer", align = (
        :left, :center))
    text!(ax, Point3f(-xin + 0.3, 0, (zi + zbot) / 2); text = "half-space",
        align = (:left, :center))
    scatter!(ax, [Point3f(0, 0, zs)]; color = :black, strokecolor = :white,
        strokewidth = 1.5, marker = :star5, markersize = 20)
    scatter!(ax, [Point3f(x, 0, top) for x in offsets]; color = :white,
        strokecolor = :black, strokewidth = 2, marker = :dtriangle, markersize = 22)
    limits!(ax, -xin, xin, 0, xin, zbot, top)
    Colorbar(fig[2, 1], hv; vertical = false, flipaxis = false,
        label = @sprintf("Uz, square-root scale, A = %.2g", A),
        ticks = ([-1, 0, 1], ["-A", "0", "A"]))

    # Uz at the receivers, drawn as it is recorded
    right = fig[1:2, 2] = GridLayout()
    axr = map(enumerate(receivers)) do (k, r)
        Axis(right[k, 1]; ylabel = "Uz", yticklabelspace = 50.0,
            xlabel = k == length(receivers) ? "t" : "",
            title = @sprintf("surface receiver at x = %.1f", r.x[1]))
    end
    traces = map(ax -> lines!(ax, tr, fill(NaN, length(tr)); color = :black), axr)
    recorded(r, t) = ifelse.(tr .<= t, r.U[3], NaN)
    colsize!(fig.layout, 2, Relative(0.3))

    # peak ground velocity |V| on the surface, updated every step
    pgv = zeros(n[1], n[2])
    anim = VideoStream(fig)
    simulate(s, m, g, receivers, Δt, nt; nout = 1, boundary,
        callback = (it, t) -> begin
            V = map(Vk -> Array(Vk[1:n[1], 1:n[2], end]), s.V)
            pgv .= max.(pgv, sqrt.(sum(v -> v .^ 2, V)))
            it % nvis == 0 || return
            hs[3] = surface()
            hv[3] = section()
            hx[3] = side()
            foreach((tl, r) -> tl[2] = recorded(r, t), traces, receivers)
            foreach(axr, receivers) do ax, r
                u = max(maximum(abs, view(r.U[3], tr .<= t)), A / 20)
                limits!(ax, 0, ttot, -1.1u, 1.1u)
            end
            title[] = @sprintf("t = %.1f", t)
            recordframe!(anim)
        end)
    E = energy(s, m, g).E
    save(results_path("layer_3d.mp4"), anim)

    # the peak ground velocity on a log scale over one decade
    fp = Figure(size = (700, 600))
    axp = Axis(fp[1, 1]; aspect = DataAspect(), title = "peak ground velocity |V|",
        xlabel = "x", ylabel = "y")
    pmax = maximum(pgv)
    hp = heatmap!(axp, xc, yc, clamp.(pgv, pmax / 10, pmax); colormap = :inferno,
        colorscale = log10)
    scatter!(axp, [0.0], [0.0]; color = :white, strokecolor = :black, strokewidth = 1.5,
        marker = :star5, markersize = 18)
    limits!(axp, -xin, xin, -xin, xin)
    Colorbar(fp[1, 2], hp)
    save(results_path("layer_3d_pgv.pdf"), fp)

    @printf("n = %s, nt = %d, Δt = %.3e\n", n, nt, Δt)
    @printf("energy left in the domain: E/E₀ = %.3e at t = %.1f\n", E / E0, ttot)
    return (; receivers, pgv, E0, E)
end

layer_3d()
