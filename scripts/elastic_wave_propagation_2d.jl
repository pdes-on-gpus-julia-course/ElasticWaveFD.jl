# Elastic Wave Propagation 2D: visualize the propagation of a point pulse in a 2D elastic medium.
#   julia -t auto --project=scripts scripts/elastic_wave_propagation_2d.jl          # CPU, all cores
include("backend.jl")
using ElasticWaveFD, CairoMakie, Printf

"""
    visualize_point_pulse(s, m, p; nvis = 10)

Run the point pulse set up by `setup_point_pulse`, showing the displacement fields and the
receiver seismograms (numerical vs. exact) every `nvis` steps and saving them to a file.
Returns the relative L2 errors `(; L2_errx, L2_erry)`.
"""
function visualize_point_pulse(s, m, p; nvis = 10)
    Ua = 1.1 * max(maximum(abs, p.Uxe), maximum(abs, p.Uye))
    xc, yc = p.grid.c
    xv, yv = p.grid.v

    fig = Figure(size = (1000, 800))
    ax = (Axis(fig[1, 1][1, 1]; aspect = DataAspect(), title = "Ux"),
        Axis(fig[2, 1][1, 1]; aspect = DataAspect(), title = "Uy"),
        Axis(fig[1, 2]; title = "Ux at the receiver"),
        Axis(fig[2, 2]; title = "Uy at the receiver", xlabel = "t"))
    plt = (
        heatmap!(ax[1], xv, yc, Array(s.U[1]); colormap = :vik, colorrange = (-Ua, Ua)),
        heatmap!(ax[2], xc, yv, Array(s.U[2]); colormap = :vik, colorrange = (-Ua, Ua)),
        lines!(ax[3], p.tr, p.receiver.Ux; label = "numerical"),
        lines!(ax[4], p.tr, p.receiver.Uy; label = "numerical"))
    for i in 1:2
        scatter!(ax[i], [p.pulse.xs], [p.pulse.ys]; color = :black, marker = :star5)
        scatter!(ax[i], [p.receiver.x], [p.receiver.y]; color = :black, marker = :dtriangle)
        Colorbar(fig[i, 1][1, 2], plt[i])
    end
    for (i, Ue) in ((3, p.Uxe), (4, p.Uye))
        lines!(ax[i], p.tr, Ue; color = :black, linestyle = :dash, label = "exact")
        ylims!(ax[i], -Ua, Ua)
    end
    axislegend(ax[3]; position = :lb)

    # make animation
    anim = VideoStream(fig)

    err = run_point_pulse(
        s, m, p; nout = nvis, callback = (it, t) -> begin
            plt[1][3] = Array(s.U[1])
            plt[2][3] = Array(s.U[2])
            plt[3][2] = p.receiver.Ux
            plt[4][2] = p.receiver.Uy
            recordframe!(anim)
        end)

    # relative L2 error of the seismograms
    @printf("Ux at the receiver: relative error = %1.3e\n", err.L2_errx)
    @printf("Uy at the receiver: relative error = %1.3e\n", err.L2_erry)
    results_dir = joinpath(@__DIR__, "..", "results")
    mkpath(results_dir)
    save(joinpath(results_dir, "elastic_wave_propagation_2d.mp4"), anim)
    return err
end

visualize_point_pulse(setup_point_pulse(backend, 256)...)
