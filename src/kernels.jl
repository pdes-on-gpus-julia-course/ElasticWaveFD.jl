# Included into one module per backend after its `@init_parallel_stencil`, with `ElasticWaveFD`,
# `State` and `Material` in scope: adds `step!` for fields stored as that backend's `Data.Array`.

@parallel_indices (ix, iy) function stresses!(σxx, σyy, τxy, Ux, Uy, K, G, Gv, _dx, _dy)
    nx, ny = size(σxx)
    if ix <= nx && iy <= ny
        εxx = (Ux[ix + 1, iy] - Ux[ix, iy]) * _dx
        εyy = (Uy[ix, iy + 1] - Uy[ix, iy]) * _dy
        θ = εxx + εyy
        λ = K[ix, iy] - 2 * G[ix, iy] / 3 # K * θ + 2 * G * (ε - θ / 3) = λ * θ + 2 * G * ε
        σxx[ix, iy] = λ * θ + 2 * G[ix, iy] * εxx
        σyy[ix, iy] = λ * θ + 2 * G[ix, iy] * εyy
    end
    if ix < nx && iy < ny
        τxy[ix + 1, iy + 1] = Gv[ix, iy] * (
            (Ux[ix + 1, iy + 1] - Ux[ix + 1, iy]) * _dy +
            (Uy[ix + 1, iy + 1] - Uy[ix, iy + 1]) * _dx
        )
    end
    return
end

# interior x and y faces
@parallel_indices (ix, iy) function velocity!(
        Vx, Vy, σxx, σyy, τxy, _ρx, _ρy, ΔtV, _dx, _dy)
    nx, ny = size(σxx)
    if ix < nx
        Vx[ix + 1, iy] += ΔtV *
                          (
                              (σxx[ix + 1, iy] - σxx[ix, iy]) * _dx +
                              (τxy[ix + 1, iy + 1] - τxy[ix + 1, iy]) * _dy
                          ) * _ρx[ix, iy]
    end
    if iy < ny
        Vy[ix, iy + 1] += ΔtV *
                          (
                              (σyy[ix, iy + 1] - σyy[ix, iy]) * _dy +
                              (τxy[ix + 1, iy + 1] - τxy[ix, iy + 1]) * _dx
                          ) * _ρy[ix, iy]
    end
    return
end

function velocities!(
        ::ElasticWaveFD.Backend, Vx, Vy, σxx, σyy, τxy, _ρx, _ρy, ΔtV, _dx, _dy)
    nx, ny = size(σxx)
    @parallel (1:nx, 1:ny) velocity!(Vx, Vy, σxx, σyy, τxy, _ρx, _ρy, ΔtV, _dx, _dy)
    return
end

function velocities!(
        backend::ElasticWaveFD.Distributed, Vx, Vy, σxx, σyy, τxy, _ρx, _ρy, ΔtV,
        _dx, _dy)
    boundary_width = backend.hide_communication
    # Interior update followed by halo exchange, i.e., no communication hiding
    if isnothing(boundary_width)
        velocities!(backend.backend, Vx, Vy, σxx, σyy, τxy, _ρx, _ρy, ΔtV, _dx, _dy)
        ElasticWaveFD.exchange_halo!(backend, Vx, Vy)
        return
    end
    # Overlap the interior update with the halo exchange, i.e., communication hiding
    nx, ny = size(σxx)
    @hide_communication boundary_width begin
        @parallel (1:nx, 1:ny, 1:1) velocity!(
            Vx, Vy, σxx, σyy, τxy, _ρx, _ρy, ΔtV, _dx, _dy)
        ElasticWaveFD.exchange_halo!(backend, Vx, Vy)
    end
    return
end

@parallel_indices (ix, iy) function displacement!(U, V, Δt)
    U[ix, iy] += Δt * V[ix, iy]
    return
end

function ElasticWaveFD.step!(backend::ElasticWaveFD.Backend, s::State{<:Data.Array},
        m::Material{<:Data.Array}, dx, dy, Δt, ΔtV)
    (; Ux, Uy, Vx, Vy, σxx, σyy, τxy) = s
    (; K, G, _ρx, _ρy, Gv) = m
    _dx, _dy = 1 / dx, 1 / dy
    nx, ny = size(σxx)
    @parallel (1:nx, 1:ny) stresses!(σxx, σyy, τxy, Ux, Uy, K, G, Gv, _dx, _dy)
    velocities!(backend, Vx, Vy, σxx, σyy, τxy, _ρx, _ρy, ΔtV, _dx, _dy)
    @parallel (1:(nx + 1), 1:ny) displacement!(Ux, Vx, Δt)
    @parallel (1:nx, 1:(ny + 1)) displacement!(Uy, Vy, Δt)
    return
end
