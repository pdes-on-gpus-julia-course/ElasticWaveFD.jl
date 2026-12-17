# Elastic Wave Propagation 3D: visualize the propagation of a point pulse in a 3D elastic medium
# on the plane through the source.
#   julia -t auto --project=scripts scripts/elastic_wave_propagation_3d.jl          # CPU, all cores
include("backend.jl")
using ElasticWaveFD, CairoMakie, Printf

"""
    visualize_point_pulse(s, m, p; nvis = 2)

Run the 3D point pulse set up by `setup_point_pulse`, showing the displacement components on the
cell-centre plane closest to the source and the receiver seismograms (numerical vs. exact) every
`nvis` steps and saving them to a file. Returns the relative L2 errors `(; L2_err)`.
"""
function visualize_point_pulse(s, m, p; nvis = 2)
    # the plane z = zc[iz]: Ux and Uy on their faces, Uz averaged from the faces below and above
    (xc, yc, zc), (xv, yv, _) = p.grid.c, p.grid.v
    iz = argmin(abs.(zc .- p.pulse.xs[3]))
    U_plane() = (Array(s.U[1][:, :, iz]), Array(s.U[2][:, :, iz]),
        Array(s.U[3][:, :, iz] .+ s.U[3][:, :, iz + 1]) ./ 2)
    Ua = 1.1 * maximum(U -> maximum(abs, U), p.Ue)

    names = ("Ux", "Uy", "Uz")
    fig = Figure(size = (1000, 1100))
    ax = map(1:3) do k
        return (
            Axis(fig[k, 1][1, 1]; aspect = DataAspect(),
                title = @sprintf("%s on z = %.2f", names[k], zc[iz])),
            Axis(fig[k, 2]; title = "$(names[k]) at the receiver",
                xlabel = k == 3 ? "t" : ""))
    end
    U0 = U_plane()
    plt = map(((xv, yc), (xc, yv), (xc, yc)), 1:3) do (x, y), k
        return heatmap!(ax[k][1], x, y, U0[k]; colormap = :vik, colorrange = (-Ua, Ua))
    end
    trace = map(k -> lines!(ax[k][2], p.tr, p.receiver.U[k]; label = "numerical"), 1:3)
    for k in 1:3
        scatter!(ax[k][1], [p.pulse.xs[[1, 2]]]; color = :black, marker = :star5)
        scatter!(ax[k][1], [p.receiver.x[[1, 2]]]; color = :black, marker = :dtriangle)
        Colorbar(fig[k, 1][1, 2], plt[k])
        lines!(ax[k][2], p.tr, p.Ue[k]; color = :black, linestyle = :dash, label = "exact")
        ylims!(ax[k][2], -Ua, Ua)
    end
    axislegend(ax[1][2]; position = :lb)

    # make animation
    anim = VideoStream(fig)
    err = run_point_pulse(s, m, p; nout = nvis,
        callback = (it, t) -> begin
            U = U_plane()
            foreach(k -> plt[k][3] = U[k], 1:3)
            foreach(k -> trace[k][2] = p.receiver.U[k], 1:3)
            recordframe!(anim)
        end)

    # relative L2 error of the seismograms
    for k in 1:3
        @printf("%s at the receiver: relative error = %1.3e\n", names[k], err.L2_err[k])
    end
    results_dir = joinpath(@__DIR__, "..", "results")
    mkpath(results_dir)
    save(joinpath(results_dir, "elastic_wave_propagation_3d.mp4"), anim)
    return err
end

pulse = PointPulse(; xs = (0.0, 0.0, 0.0), ε = 0.3, Aφ = 0.15, Aψ = (0.0, 0.1, 0.1))
# receiver in the plane; the first wall reflection reaches it after ttot
visualize_point_pulse(setup_point_pulse(
    backend, (128, 128, 128); l = (6.0, 6.0, 6.0), pulse, xr = (1.2, 0.6, 0.0), ttot = 3.6)...)
