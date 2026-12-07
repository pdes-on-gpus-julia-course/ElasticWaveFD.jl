# Plotting shared by the showcase scripts: the P or S part of the wavefield over the medium.
using ElasticWaveFD, CairoMakie

# diverging colour map, transparent around zero so that the medium shows through
const wave_colormap = cgrad([RGBAf(0.05, 0.2, 0.75, 1), RGBAf(0.6, 0.75, 1, 0.6),
    RGBAf(1, 1, 1, 0), RGBAf(1, 0.65, 0.55, 0.6), RGBAf(0.7, 0.05, 0.05, 1)])

"""
    wavefield_panel!(ax, g::Grid, medium, s::State; part = :P, amplitude) -> update!

Draw `medium`'s P-wave velocity in grey on the axis `ax` and over it the P part `∇⋅U`
(`part = :P`) or the S part `∇×U` (`part = :S`) of `s`'s displacement, saturating at
`± amplitude`. `update!(s)` redraws the wavefield from the state `s`.
"""
function wavefield_panel!(ax, g::Grid, medium, s::State; part = :P, amplitude)
    (; dx, dy, xc, yc, xv, yv) = g
    vp = [(p = medium(x, y); sqrt((p.K + 4p.G / 3) / p.ρ)) for x in xc, y in yc]
    heatmap!(ax, xc, yc, vp; colormap = Reverse(:grays), colorrange = (0, 1.5maximum(vp)))
    field(s) = part === :P ? divergence(Array(s.Ux), Array(s.Uy), dx, dy) :
               curl(Array(s.Ux), Array(s.Uy), dx, dy)
    x, y = part === :P ? (xc, yc) : (xv[2:(end - 1)], yv[2:(end - 1)])
    hm = heatmap!(ax, x, y, field(s); colormap = wave_colormap,
        colorrange = (-amplitude, amplitude))
    return s -> (hm[3] = field(s))
end

"""
    p_amplitude(g::Grid, s::State)

Largest `|∇⋅U|` of the state `s`: a scale for the colour range of
[`wavefield_panel!`](@ref).
"""
p_amplitude(g::Grid, s::State) = maximum(abs,
    divergence(Array(s.Ux), Array(s.Uy), g.dx, g.dy))

"""
    results_path(file)

Path of `file` in the repository's `results` directory, which is created if missing.
"""
function results_path(file)
    dir = joinpath(@__DIR__, "..", "results")
    mkpath(dir)
    return joinpath(dir, file)
end
