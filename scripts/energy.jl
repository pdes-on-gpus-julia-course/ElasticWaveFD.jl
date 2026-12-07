# Energy: check for different resolutionsthat the total energy is conserved overall and shows now drift.
#   julia -t auto --project=scripts scripts/energy.jl          # CPU, all cores
include("backend.jl")
using ElasticWaveFD, CairoMakie, Printf

"""
    energy_history(nx; ttot) -> (t, E, Ek, Ep)

Run the point pulse on an `nx × nx` grid up to `ttot` and record the energies after every step.
Index 1 is the initial state (at rest, all energy elastic).
"""
function energy_history(nx; ttot = 50.0)
    s, m, p = setup_point_pulse(backend, nx; ttot)
    _dx, _dy = 1.0 / p.grid.dx, 1.0 / p.grid.dy
    e0 = energy(s, m, _dx, _dy)
    t, E, Ek, Ep = [0.0], [e0.E], [e0.Ek], [e0.Ep]
    run_point_pulse(
        s, m, p; nout = 1, callback = (it, ti) -> begin
            e = energy(s, m, _dx, _dy)
            push!(t, ti)
            push!(E, e.E)
            push!(Ek, e.Ek)
            push!(Ep, e.Ep)
        end)
    return t, E, Ek, Ep
end

nxs = (64, 128, 256)
results = Dict(nx => energy_history(nx) for nx in nxs)

println("\nEnergy conservation up to t = 50")
@printf("%6s %12s %16s %8s %18s\n", "nx", "E₀", "max|E-E₀|/E₀", "ratio", "drift (E)/E₀")
osc = zeros(length(nxs))
for (i, nx) in enumerate(nxs)
    t, E, Ek, Ep = results[nx]
    E0 = E[1]
    osc[i] = maximum(abs, E .- E0) / E0
    n = length(E) ÷ 10
    drift = (sum(E[(end - n + 1):end]) - sum(E[1:n])) / n / E0
    ratio = i == 1 ? "-" : @sprintf("%.2f", osc[i - 1] / osc[i])
    @printf("%6d %12.5e %16.3e %8s %18.3e\n", nx, E0, osc[i], ratio, drift)
end

# visualisation at nx = 128
fig = Figure(size = (1000, 420))
t, E, Ek, Ep = results[128]
ax1 = Axis(fig[1, 1]; xlabel = "t", ylabel = "energy", title = "Kinetic and elastic energy, nx = 128")
lines!(ax1, t, Ek; label = "kinetic")
lines!(ax1, t, Ep; label = "elastic")
lines!(ax1, t, E; label = "total", color = :black)
axislegend(ax1; position = :rc)
ax2 = Axis(fig[1, 2]; xlabel = "t", ylabel = "(E - E₀) / E₀", title = "Total energy")
for nx in nxs
    ti, Ei, _, _ = results[nx]
    lines!(ax2, ti, (Ei .- Ei[1]) ./ Ei[1]; label = "nx = $nx")
end
axislegend(ax2; position = :rb)
isinteractive() && display(fig)
results_dir = joinpath(@__DIR__, "..", "results")
mkpath(results_dir)
save(joinpath(results_dir, "energy.pdf"), fig)
