# Included into one module per backend after its `@init_parallel_stencil`, with `step!` imported:
# adds `step!` for fields stored as that backend's `Data.Array`.
# The type annotations `Data.Array` prevent mixed usage, for example where `Ux` is a `CuArray` 
# and `σxx` is a `Vector`.

@views function step!(
        Ux::Data.Array, Uy::Data.Array, Vx::Data.Array, Vy::Data.Array,
        θ::Data.Array, σxx::Data.Array, σyy::Data.Array, τxy::Data.Array,
        K::Data.Array, G::Data.Array, ρx::Data.Array, ρy::Data.Array, Gv::Data.Array,
        dx, dy, Δt, ΔtV)
    # elastic stresses from the displacements
    @. θ = (Ux[2:end, :] - Ux[1:(end - 1), :]) / dx +
           (Uy[:, 2:end] - Uy[:, 1:(end - 1)]) / dy
    @. σxx = K * θ + 2 * G * ((Ux[2:end, :] - Ux[1:(end - 1), :]) / dx - θ / 3)
    @. σyy = K * θ + 2 * G * ((Uy[:, 2:end] - Uy[:, 1:(end - 1)]) / dy - θ / 3)
    @. τxy[2:(end - 1), 2:(end - 1)] = Gv * (
        (Ux[2:(end - 1), 2:end] - Ux[2:(end - 1), 1:(end - 1)]) / dy +
        (Uy[2:end, 2:(end - 1)] - Uy[1:(end - 1), 2:(end - 1)]) / dx
    )
    # velocities from the momentum balance, using the new stresses
    @. Vx[2:(end - 1), :] += ΔtV * (
        (σxx[2:end, :] - σxx[1:(end - 1), :]) / dx +
        (τxy[2:(end - 1), 2:end] - τxy[2:(end - 1), 1:(end - 1)]) / dy
    ) / ρx
    @. Vy[:, 2:(end - 1)] += ΔtV * (
        (σyy[:, 2:end] - σyy[:, 1:(end - 1)]) / dy +
        (τxy[2:end, 2:(end - 1)] - τxy[1:(end - 1), 2:(end - 1)]) / dx
    ) / ρy
    # displacements, using the new velocities
    @. Ux += Δt * Vx
    @. Uy += Δt * Vy
    return
end
