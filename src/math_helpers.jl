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