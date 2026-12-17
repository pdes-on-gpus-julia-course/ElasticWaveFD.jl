# Elastic Wave Propagation 3D: visualize the propagation of a point pulse in a 3D elastic medium
# on the plane through the source; exact solution only for now.
#   julia -t auto --project=scripts scripts/elastic_wave_propagation_3d.jl          # CPU, all cores
include("backend.jl")
using ElasticWaveFD, CairoMakie, Printf
using ElasticWaveFD: Grid, stable_time_step_size

"""
    visualize_point_pulse(n; l = 6.0, ttot = 4.5, nvis = 2)

Show the exact solution of a 3D point pulse on a grid of `n` cells per axis: the displacement
components on the plane `z = zs` through the source and the seismograms at the receiver, every
`nvis` time steps, and save them to a file.
"""
function visualize_point_pulse(n; l = 6.0, ttot = 4.5, nvis = 2)
    vp, vs = 1.0, 1 / sqrt(3)
    pulse = PointPulse(; xs = (0.0, 0.0, 0.0), ε = 0.3, Aφ = 0.15, Aψ = (0.0, 0.1, 0.1))
    # receiver in the plane; the first wall reflection reaches it after ttot
    xr = (1.2, 0.6, 0.0)
    g = Grid(backend, (n, n, n); l = (l, l, l))
    _, nt = stable_time_step_size(g, vp, ttot)
    tr = LinRange(0, ttot, nt + 1)
    Ue = ntuple(k -> [U_exact(pulse, vp, vs, xr, t)[k] for t in tr], 3)

    # displacement on the cell centres of the plane z = zs
    xc, yc, zc = g.c
    iz = argmin(abs.(zc .- pulse.xs[3]))
    U_plane(t) = [U_exact(pulse, vp, vs, (x, y, zc[iz]), t) for x in xc, y in yc]
    Ua = 1.1 * maximum(U -> maximum(abs, U), Ue)

    names = ("Ux", "Uy", "Uz")
    fig = Figure(size = (1000, 1100))
    ax = map(1:3) do k
        return (
            Axis(fig[k, 1][1, 1]; aspect = DataAspect(),
                title = @sprintf("%s on z = %.2f", names[k], zc[iz])),
            Axis(fig[k, 2]; title = "$(names[k]) at the receiver",
                xlabel = k == 3 ? "t" : ""))
    end
    U0 = U_plane(0.0)
    plt = map(1:3) do k
        return heatmap!(ax[k][1], xc, yc, getindex.(U0, k); colormap = :vik,
            colorrange = (-Ua, Ua))
    end
    tnow = Observable(0.0)
    for k in 1:3
        scatter!(ax[k][1], [pulse.xs[[1, 2]]]; color = :black, marker = :star5)
        scatter!(ax[k][1], [xr[[1, 2]]]; color = :black, marker = :dtriangle)
        Colorbar(fig[k, 1][1, 2], plt[k])
        lines!(ax[k][2], tr, Ue[k]; color = :black, linestyle = :dash, label = "exact")
        vlines!(ax[k][2], tnow; color = :gray)
        ylims!(ax[k][2], -Ua, Ua)
    end
    axislegend(ax[1][2]; position = :lb)

    # make animation
    anim = VideoStream(fig)
    for t in tr[unique([1:nvis:(nt + 1); nt + 1])]
        U = U_plane(t)
        foreach(k -> plt[k][3] = getindex.(U, k), 1:3)
        tnow[] = t
        recordframe!(anim)
    end

    results_dir = joinpath(@__DIR__, "..", "results")
    mkpath(results_dir)
    save(joinpath(results_dir, "elastic_wave_propagation_3d.mp4"), anim)
    return
end

visualize_point_pulse(128)
