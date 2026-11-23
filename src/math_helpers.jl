"""
    divergence(Ux, Uy, dx, dy) -> θ

Discrete divergence `∇⋅U = ∂Ux/∂x + ∂Uy/∂y` of the staggered displacement field, located in the
cell centres (`nx × ny`). This is the volumetric strain, the P-wave part of the motion.
"""
@views function divergence(Ux, Uy, dx, dy)
    return @. (Ux[2:end, :] - Ux[1:(end - 1), :]) / dx +
              (Uy[:, 2:end] - Uy[:, 1:(end - 1)]) / dy
end

"""
    curl(Ux, Uy, dx, dy) -> ω

Discrete curl `(∇×U) = ∂Uy/∂x - ∂Ux/∂y` of the staggered displacement field, located in the
interior vertices (`(nx-1) × (ny-1)`). This is the rotation, the S-wave part of the motion.
"""
@views function curl(Ux, Uy, dx, dy)
    return @. (Uy[2:end, 2:(end - 1)] - Uy[1:(end - 1), 2:(end - 1)]) / dx -
              (Ux[2:(end - 1), 2:end] - Ux[2:(end - 1), 1:(end - 1)]) / dy
end

"""
    norm_L2(A, dx, dy)

Helper function to compute the discrete L2 norm `√(∫ A² dA)` of a grid function with cell size `dx × dy`. This is used 
to compare the curl and the divergence which live on grids of different size (centres, vertices).
"""
norm_L2(A, dx, dy) = sqrt(dx * dy) * norm(A)

"""
    energy(p) -> (; E, Ek, Ep)

Total energy `E = ∫ ½ρ|V|² + ½ σ:ε dA` of the state `p` (as returned by `setup_point_pulse`).

- `Ek`: kinetic energy `½ρ(Vx² + Vy²)`, with `Vx`, `Vy` on the interior faces.
- `Ep`: elastic energy `½ σ:ε` of the current displacement `U`. With Hooke's law this is
  `½[Kθ² + 2G(εxx² + εyy² - θ²/3)]` in the cell centres plus `½ G γ²` in the interior vertices,
  where `θ = ∇⋅U` and `γ = ∂Ux/∂y + ∂Uy/∂x = 2εxy`.
- `E = Ek + Ep`.
  It is only meaningful inside a callback (before the first step the stored stresses are zero).
"""
@views function energy(p)
    (; Ux, Uy, Vx, Vy, σxx, σyy, τxy, K, G, Gv, ρx, ρy, dx, dy) = p
    # kinetic energy
    Ek = 0.5 * (sum(ρx .* Vx[2:(end - 1), :] .^ 2) + sum(ρy .* Vy[:, 2:(end - 1)] .^ 2))
    # strains of the current displacement
    εxx = (Ux[2:end, :] .- Ux[1:(end - 1), :]) ./ dx
    εyy = (Uy[:, 2:end] .- Uy[:, 1:(end - 1)]) ./ dy
    θ = εxx .+ εyy
    γ = (Ux[2:(end - 1), 2:end] .- Ux[2:(end - 1), 1:(end - 1)]) ./ dy .+
        (Uy[2:end, 2:(end - 1)] .- Uy[1:(end - 1), 2:(end - 1)]) ./ dx
    # elastic energy
    Ep = 0.5 * (sum(@. K * θ^2 + 2G * (εxx^2 + εyy^2 - θ^2 / 3)) + sum(@. Gv * γ^2))
    dA = dx * dy
    return (; E = (Ek + Ep) * dA, Ek = Ek * dA, Ep = Ep * dA)
end
