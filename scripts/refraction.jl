# Refraction experiment: a P point source above a faster layer, recorded along a line of
# receivers at the source depth. Beyond the critical distance the head wave, travelling
# along the interface in the fast layer, arrives; beyond the crossover distance it arrives
# first. The record section is compared with the ray-theory travel times, and the
# velocities of both layers are recovered from the slopes of the first arrivals.
#   julia -t auto --project=scripts scripts/refraction.jl          # CPU, all cores
include("backend.jl")
using ElasticWaveFD, CairoMakie, Printf

# ray-theory travel times at offset x, source and receivers at height h above the interface
direct_time(x, v) = x / v
reflected_time(x, h, v) = hypot(x, 2h) / v
function head_wave_time(x, h, v1, v2)
    θc = asin(v1 / v2)
    return x ≥ 2h * tan(θc) ? x / v2 + 2h * cos(θc) / v1 : NaN
end
# converted reflection, down as P (vp) and up as S (vs): the ray parameter by bisection
function converted_time(x, h, vp, vs)
    offset(q) = h * q * vp / sqrt(1 - (q * vp)^2) + h * q * vs / sqrt(1 - (q * vs)^2)
    lo, hi = 0.0, (1 - 1e-12) / vp
    for _ in 1:100
        q = (lo + hi) / 2
        offset(q) < x ? (lo = q) : (hi = q)
    end
    q = (lo + hi) / 2
    return h / (vp * sqrt(1 - (q * vp)^2)) + h / (vs * sqrt(1 - (q * vs)^2))
end

# time of the largest displacement |U| of a receiver's trace within t0 ± 0.4
function pick(tr, r, t0)
    (; Ux, Uy) = r
    window = findall(t -> abs(t - t0) ≤ 0.4, tr)
    return tr[window[argmax(hypot.(Ux[window], Uy[window]))]]
end

# least-squares line t = a + b x, returns (a, b)
function line_fit(x, t)
    A = [ones(length(x)) x]
    return Tuple(A \ t)
end

"""
    refraction(; nx = 512, ny = 384, lx = 16.0, ly = 12.0, ttot = 8.5, xs = -4.0, ys = 2.0,
               h = 1.0, upper = (ρ = 1.0, vp = 1.0), lower = (ρ = 2.0, vp = 2.0),
               offsets = 0.25:0.125:8.0, nvis = 20)

Point P source at `(xs, ys)`, the interface `h` below it between the Poisson solids `upper`
and `lower`, receivers at the source depth at `offsets` to the right. Saves the wavefield
animation and the record section with the ray-theory travel times, and prints the velocities
and the crossover distance recovered from the first arrivals against ray theory.
"""
function refraction(; nx = 512, ny = 384, lx = 16.0, ly = 12.0, ttot = 8.5, xs = -4.0,
        ys = 2.0, h = 1.0, upper = (ρ = 1.0, vp = 1.0), lower = (ρ = 2.0, vp = 2.0),
        offsets = 0.25:0.125:8.0, nvis = 20)
    g = Grid(backend, nx, ny; lx, ly)
    (; dx, dy, xc, yc, xv, yv) = g
    yi = ys - h
    up, low = Homogeneous(; upper...), Homogeneous(; lower...)
    m = Material(g, (x, y) -> y < yi ? low(x, y) : up(x, y))
    v1, v2, vs1 = upper.vp, lower.vp, upper.vp / sqrt(3)

    Δt, nt = stable_time_step_size(g, max(v1, v2), ttot)
    s = State(backend, g.n...)
    pulse = PointPulse(; xs, ys, Aψ = 0.0)
    set_initial!(s, g, initial_displacement(pulse))
    receivers = [Receiver(g, xs + x, ys, nt) for x in offsets]
    tr = LinRange(0, ttot, nt + 1)

    # wavefield video
    Ua = 0.05 * maximum(abs, Array(s.Ux))
    fig = Figure(size = (1200, 500))
    ax = (Axis(fig[1, 1]; aspect = DataAspect(), title = "Ux"),
        Axis(fig[1, 2]; aspect = DataAspect(), title = "Uy"))
    hm = (heatmap!(ax[1], xv, yc, Array(s.Ux); colormap = :vik, colorrange = (-Ua, Ua)),
        heatmap!(ax[2], xc, yv, Array(s.Uy); colormap = :vik, colorrange = (-Ua, Ua)))
    for a in ax
        hlines!(a, yi; color = :black, linestyle = :dash)
        scatter!(a, [xs], [ys]; color = :black, marker = :star5)
        scatter!(a, xs .+ offsets[1:8:end], fill(ys, length(offsets[1:8:end]));
            color = :black, marker = :dtriangle, markersize = 6)
    end
    anim = VideoStream(fig)
    _dx, _dy = 1 / dx, 1 / dy
    E0 = energy(s, m, _dx, _dy).E
    simulate(backend, s, m, receivers, dx, dy, Δt, nt; nout = nvis,
        callback = (it, t) -> begin
            hm[1][3] = Array(s.Ux)
            hm[2][3] = Array(s.Uy)
            recordframe!(anim)
        end)
    E = energy(s, m, _dx, _dy).E

    # record section, each trace scaled by √offset against the geometrical spreading
    gain = sqrt.(offsets)
    Ux = reduce(hcat, (r.Ux for r in receivers)) .* gain'
    Uy = reduce(hcat, (r.Uy for r in receivers)) .* gain'
    Us = 0.2 * maximum(abs, Uy)
    fs = Figure(size = (1200, 600))
    curves = (("direct P", x -> direct_time(x, v1)),
        ("reflected PP", x -> reflected_time(x, h, v1)),
        ("converted PS", x -> converted_time(x, h, v1, vs1)),
        ("head wave", x -> head_wave_time(x, h, v1, v2)))
    for (j, (name, U)) in enumerate((("Ux", Ux), ("Uy", Uy)))
        a = Axis(fs[1, j]; title = name, xlabel = "offset", ylabel = "t", yreversed = true)
        heatmap!(a, offsets, tr, permutedims(U); colormap = :grays, colorrange = (-Us, Us))
        for (label, T) in curves
            lines!(a, offsets, T.(offsets); label, linewidth = 2)
        end
        j == 2 && axislegend(a; position = :lb)
    end

    # first arrivals: direct P before the crossover, the head wave where the leading tail of
    # the direct P (the pulse is algebraic) no longer reaches its window
    θc = asin(v1 / v2)
    xco = 2h * sqrt((v2 + v1) / (v2 - v1))
    near = findall(x -> 1.0 ≤ x ≤ 0.6xco, offsets)
    far = findall(x -> 1.75xco ≤ x, offsets)
    tnear = [pick(tr, receivers[i], direct_time(offsets[i], v1)) for i in near]
    tfar = [pick(tr, receivers[i], head_wave_time(offsets[i], h, v1, v2)) for i in far]
    a1, b1 = line_fit(offsets[near], tnear)
    a2, b2 = line_fit(offsets[far], tfar)

    @printf("nx × ny = %d × %d, nt = %d, Δt = %.3e\n", nx, ny, nt, Δt)
    @printf("total energy: (E - E₀)/E₀ = %.3e at t = %.1f\n", (E - E0) / E0, ttot)
    @printf("%-28s %10s %10s\n", "from the first arrivals", "measured", "theory")
    @printf("%-28s %10.4f %10.4f\n", "upper vp (direct P slope)", 1 / b1, v1)
    @printf("%-28s %10.4f %10.4f\n", "lower vp (head wave slope)", 1 / b2, v2)
    @printf("%-28s %10.4f %10.4f\n", "intercept time - pick lag", a2 - a1,
        2h * cos(θc) / v1)
    @printf("%-28s %10.4f %10.4f\n", "crossover distance", (a2 - a1) / (b1 - b2), xco)

    results_dir = joinpath(@__DIR__, "..", "results")
    mkpath(results_dir)
    save(joinpath(results_dir, "refraction.mp4"), anim)
    save(joinpath(results_dir, "refraction_section.png"), fs)
    return (; receivers, offsets, tr, measured = (; v1 = 1 / b1, v2 = 1 / b2))
end

refraction()
