# `A` without its last (lo) or first (hi) entry along axis `k`.
lo(A, k) = selectdim(A, k, 1:(size(A, k) - 1))
hi(A, k) = selectdim(A, k, 2:size(A, k))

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
    energy(s::State{2}, m::Material{2}, _dx, _dy) -> (; E, Ek, Ep)

Total energy `E = ∫ ½ρ|V|² + ½ σ:ε dA` of the state `s` in the medium `m`.

- `Ek`: kinetic energy `½ρ(Vx² + Vy²)`, with `Vx`, `Vy` on the interior faces and the faces
  of a free surface (half a cell).
- `Ep`: elastic energy `½ σ:ε` of the current displacement `U`. With Hooke's law this is
  `½[Kθ² + 2G(εxx² + εyy² - θ²/3)]` in the cell centres plus `½ G γ²` in the interior vertices,
  where `θ = ∇⋅U` and `γ = ∂Ux/∂y + ∂Uy/∂x = 2εxy`.
- `E = Ek + Ep`.
"""
@views function energy(s::State{2}, m::Material{2}, _dx, _dy)
    (Ux, Uy), (Vx, Vy) = s.U, s.V
    (; K, G) = m
    (_ρx, _ρy), (Gv,) = m._ρ, m.Gv
    # kinetic energy
    Ek = 0.5 * (sum(Vx[2:(end - 1), :] .^ 2 ./ _ρx) + sum(Vy[:, 2:(end - 1)] .^ 2 ./ _ρy))
    # free surface: faces hold half a cell (zero for a free-slip wall)
    Ek += 0.25 * sum(Vy[:, end] .^ 2 ./ _ρy[:, end])
    # strains of the current displacement
    εxx = (Ux[2:end, :] .- Ux[1:(end - 1), :]) .* _dx
    εyy = (Uy[:, 2:end] .- Uy[:, 1:(end - 1)]) .* _dy
    θ = εxx .+ εyy
    γ = (Ux[2:(end - 1), 2:end] .- Ux[2:(end - 1), 1:(end - 1)]) .* _dy .+
        (Uy[2:end, 2:(end - 1)] .- Uy[1:(end - 1), 2:(end - 1)]) .* _dx
    # elastic energy
    Ep = 0.5 * (sum(@. K * θ^2 + 2G * (εxx^2 + εyy^2 - θ^2 / 3)) + sum(@. Gv * γ^2))
    dA = 1.0 / (_dx * _dy)
    return (; E = (Ek + Ep) * dA, Ek = Ek * dA, Ep = Ep * dA)
end

"""
    receiver_stencil(xg, yg, x, y) -> (i, j, wx, wy)

Indices and weights for bilinear interpolation at `(x, y)` of a field whose values live at the
uniform coordinates `xg`, `yg`. Indices are clamped so that `i+1`, `j+1` stay in range; outside the
outermost sample points this becomes linear extrapolation.
"""
function receiver_stencil(xg, yg, x, y)
    # compute the corresponding grid coordinates
    sx = (x - first(xg)) / step(xg)
    sy = (y - first(yg)) / step(yg)
    # get the lower-left corner of the interpolation stencil
    i = clamp(floor(Int, sx) + 1, 1, length(xg) - 1)
    j = clamp(floor(Int, sy) + 1, 1, length(yg) - 1)
    return (i, j, sx - (i - 1), sy - (j - 1))
end

"""
    bilinear_interp(A, (i, j, wx, wy))

Bilinear interpolation of `A` with a stencil from [`receiver_stencil`](@ref). A `Matrix` (on the
CPU) is read in place; any other array, e.g. a `CuArray` on the GPU, first has the 2×2 block of
the stencil copied to the CPU, where the interpolation is done.
In Distributed mode, the receiver may be owned by another process, in which case the stencil is
`nothing` and the result is zero.
"""
function bilinear_interp(A::Matrix, (i, j, wx, wy)::Tuple)
    return (1 - wx) * (1 - wy) * A[i, j] + wx * (1 - wy) * A[i + 1, j] +
           (1 - wx) * wy * A[i, j + 1] + wx * wy * A[i + 1, j + 1]
end

function bilinear_interp(A::AbstractMatrix, (i, j, wx, wy)::Tuple)
    return bilinear_interp(Array(A[i:(i + 1), j:(j + 1)]), (1, 1, wx, wy))
end

bilinear_interp(A::AbstractMatrix, ::Nothing) = zero(eltype(A))
