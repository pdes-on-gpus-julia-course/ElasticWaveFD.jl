using ElasticWaveFD, CairoMakie, Printf, LinearAlgebra

# physics
lx = 8.0             # domain width
ly = 8.0             # domain height
# homogeneous medium: density, P- and S-wave velocities (Poisson solid, vp/vs = √3)
ρ0 = 1.0
vp = 1.0
vs = vp / sqrt(3)
# source: P and S potentials φ = Aφ ε / (r² + ε²)^(3/2), same for ψ, U = ∇φ + ∇×ψ, at rest at t = 0
Aφ = 0.15            # P-potential amplitude
Aψ = 0.15            # S-potential amplitude
ε = 0.3             # pulse width
xs = -1.5            # source position
ys = 0.0
# receiver, shifted in x from the source
xr = 1.5
yr = 0.0
ttot = 7.0             # total time, before the waves reflected from the boundaries arrive at the receiver
# numerics
nx = 256
ny = 256
nvis = 10
# preprocessing
dx = lx / nx
dy = ly / ny
xc = LinRange(-lx/2+dx/2, lx/2-dx/2, nx)
yc = LinRange(-ly/2+dy/2, ly/2-dy/2, ny)
xv = LinRange(-lx/2, lx/2, nx+1)
yv = LinRange(-ly/2, ly/2, ny+1)
# time step: CFL condition of the staggered grid scheme, total time divided in equal steps
Δt = 1 / (vp * sqrt(1 / dx^2 + 1 / dy^2)) / 1.1
nt = ceil(Int, ttot / Δt)
Δt = ttot / nt
# receiver: Ux on the x-face and Uy on the y-face closest to (xr, yr)
ixr = round(Int, (xr + lx / 2) / dx) + 1
iyr = round(Int, (yr + ly / 2) / dy) + 1
# initialisation
Ux = zeros(nx+1, ny)     # x-displacement, zero on the left and right boundaries
Uy = zeros(nx, ny+1)     # y-displacement, zero on the bottom and top boundaries
Vx = zeros(nx+1, ny)     # x-velocity
Vy = zeros(nx, ny+1)     # y-velocity
θ = zeros(nx, ny)       # volumetric strain ∇⋅U
σxx = zeros(nx, ny)       # normal stresses
σyy = zeros(nx, ny)
τxy = zeros(nx+1, ny+1)   # shear stress, zero on the boundaries (free slip)
# material properties in cell centres
ρ = fill(ρ0, nx, ny)
G = fill(ρ0 * vs^2, nx, ny)
K = fill(ρ0 * vp^2 - 4 / 3 * ρ0 * vs^2, nx, ny)
# densities on the interior faces (arithmetic average), shear modulus in the interior vertices (harmonic average)
ρx = zeros(nx-1, ny)
ρy = zeros(nx, ny-1)
Gv = zeros(nx-1, ny-1)
@. ρx = 0.5 * (ρ[1:(end - 1), :] + ρ[2:end, :])
@. ρy = 0.5 * (ρ[:, 1:(end - 1)] + ρ[:, 2:end])
@. Gv = 4 / (
    1 / G[1:(end - 1), 1:(end - 1)] +
    1 / G[2:end, 1:(end - 1)] +
    1 / G[1:(end - 1), 2:end] +
    1 / G[2:end, 2:end]
)
# initial conditions: gradient and curl of the potentials, velocities are zero
@. Ux = -3ε * (Aφ * (xv - xs) + Aψ * (yc' - ys)) /
        ((xv - xs)^2 + (yc' - ys)^2 + ε^2)^(5 / 2)
@. Uy = -3ε * (Aφ * (yv' - ys) - Aψ * (xc - xs)) /
        ((xc - xs)^2 + (yv' - ys)^2 + ε^2)^(5 / 2)
# seismograms
tr = LinRange(0, ttot, nt + 1)
Uxr = fill(NaN, nt + 1)
Uyr = fill(NaN, nt + 1)
Uxe = [U_exact(xs, ys, vp, vs, Aφ, Aψ, ε, xv[ixr], yc[iyr], t)[1] for t in tr]
Uye = [U_exact(xs, ys, vp, vs, Aφ, Aψ, ε, xc[ixr], yv[iyr], t)[2] for t in tr]
Uxr[1] = Ux[ixr, iyr]
Uyr[1] = Uy[ixr, iyr]
Ua = 1.1 * max(maximum(abs, Uxe), maximum(abs, Uye))

fig = Figure(size = (1000, 800))
ax = (Axis(fig[1, 1][1, 1]; aspect = DataAspect(), title = "Ux"),
    Axis(fig[2, 1][1, 1]; aspect = DataAspect(), title = "Uy"),
    Axis(fig[1, 2]; title = "Ux at the receiver"),
    Axis(fig[2, 2]; title = "Uy at the receiver", xlabel = "t"))
plt = (heatmap!(ax[1], xv, yc, Ux; colormap = :vik, colorrange = (-Ua, Ua)),
    heatmap!(ax[2], xc, yv, Uy; colormap = :vik, colorrange = (-Ua, Ua)),
    lines!(ax[3], tr, Uxr; label = "numerical"),
    lines!(ax[4], tr, Uyr; label = "numerical"))
for i in 1:2
    scatter!(ax[i], [xs], [ys]; color = :black, marker = :star5)
    scatter!(ax[i], [xr], [yr]; color = :black, marker = :dtriangle)
    Colorbar(fig[i, 1][1, 2], plt[i])
end
for (i, Ue) in ((3, Uxe), (4, Uye))
    lines!(ax[i], tr, Ue; color = :black, linestyle = :dash, label = "exact")
    ylims!(ax[i], -Ua, Ua)
end
axislegend(ax[3]; position = :lb)
display(fig)

# make animation
anim = VideoStream(fig)

simulate(
    Ux, Uy, Vx, Vy, θ, σxx, σyy, τxy, K, G, ρx, ρy, Gv, Uxr, Uyr, ixr, iyr, dx, dy, Δt, nt;
    nout = nvis, callback = (it, t) -> begin
        @printf("it = %d, t = %1.3f, max|Ux| = %1.3f, max|Uy| = %1.3f\n",
            it, t, maximum(abs, Ux), maximum(abs, Uy))
        plt[1][3] = Ux
        plt[2][3] = Uy
        plt[3][2] = Uxr
        plt[4][2] = Uyr
        display(fig)
        recordframe!(anim)
    end)

# relative L2 error of the seismograms
@printf("Ux at the receiver: relative error = %1.3e\n", norm(Uxr - Uxe) / norm(Uxe))
@printf("Uy at the receiver: relative error = %1.3e\n", norm(Uyr - Uye) / norm(Uye))
save("elastic_wave_propagation_2d.mp4", anim)
