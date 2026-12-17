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

# interior x and y faces; in the absorbing layers, the velocities are damped with the rate η
# (implicitly, V_new = (V + ΔtV a) / (1 + η ΔtV)). The global position of a face, for the layers
# and the free surface, is the local index plus the offset (`ox`, `oy`) of the local grid in the
# global one of `nxg × nyg` cells.
@parallel_indices (ix, iy) function velocity!(
        Vx, Vy, σxx, σyy, τxy, _ρx, _ρy, ΔtV, _dx, _dy,
        free_surface, nb, η0x, η0y, ox, oy, nxg, nyg)
    nx, ny = size(σxx)
    if ix < nx
        gx, gy = ox + ix + 1, oy + iy
        η = ElasticWaveFD.damping_rate(
            η0x, η0y, nb, free_surface, gx - 1, nxg + 1 - gx, gy - 0.5, nyg - gy + 0.5)
        Vx[ix + 1, iy] = (Vx[ix + 1, iy] +
                          ΔtV *
                          (
                              (σxx[ix + 1, iy] - σxx[ix, iy]) * _dx +
                              (τxy[ix + 1, iy + 1] - τxy[ix + 1, iy]) * _dy
                          ) * _ρx[ix, iy]) / (1 + η * ΔtV)
    end
    if iy < ny
        gx, gy = ox + ix, oy + iy + 1
        η = ElasticWaveFD.damping_rate(
            η0x, η0y, nb, free_surface, gx - 0.5, nxg - gx + 0.5, gy - 1, nyg + 1 - gy)
        Vy[ix, iy + 1] = (Vy[ix, iy + 1] +
                          ΔtV *
                          (
                              (σyy[ix, iy + 1] - σyy[ix, iy]) * _dy +
                              (τxy[ix + 1, iy + 1] - τxy[ix, iy + 1]) * _dx
                          ) * _ρy[ix, iy]) / (1 + η * ΔtV)
    end
    # free surface: the top faces of the global domain move too. There σyy = 0, which the
    # mirror image σyy = -σyy[ix, ny] half a cell above imposes, and τxy = 0 on the top
    # vertices (they are never updated), so ∂σyy/∂y = -2σyy[ix, ny]/Δy. The density is the one
    # of the face below.
    if free_surface && iy == ny && oy + ny == nyg
        gx = ox + ix
        η = ElasticWaveFD.damping_rate(
            η0x, η0y, nb, free_surface, gx - 0.5, nxg - gx + 0.5, nyg, 0)
        Vy[ix, ny + 1] = (Vy[ix, ny + 1] -
                          ΔtV * 2 * σyy[ix, ny] * _dy * _ρy[ix, ny - 1]) / (1 + η * ΔtV)
    end
    return
end

function velocities!(
        g::ElasticWaveFD.Grid, Vx, Vy, σxx, σyy, τxy, _ρx, _ρy, ΔtV, _dx, _dy, b)
    nx, ny = size(σxx)
    (; free_surface, nb) = b
    (η0x, η0y), (ox, oy), (nxg, nyg) = b.η0, g.offset, g.nglobal
    @parallel (1:nx, 1:ny) velocity!(Vx, Vy, σxx, σyy, τxy, _ρx, _ρy, ΔtV, _dx, _dy,
        free_surface, nb, η0x, η0y, ox, oy, nxg, nyg)
    return
end

function velocities!(
        g::ElasticWaveFD.Grid{<:Any, <:ElasticWaveFD.Distributed}, Vx, Vy, σxx, σyy, τxy, _ρx, _ρy,
        ΔtV, _dx, _dy, b)
    boundary_width = g.backend.hide_communication
    # Interior update followed by halo exchange, i.e., no communication hiding
    if isnothing(boundary_width)
        # The interior update from the non-distributed method above
        @invoke velocities!(
            g::ElasticWaveFD.Grid, Vx, Vy, σxx, σyy, τxy, _ρx, _ρy, ΔtV, _dx, _dy, b)
        ElasticWaveFD.exchange_halo!(g.backend, Vx, Vy)
        return
    end
    # Overlap the interior update with the halo exchange, i.e., communication hiding
    nx, ny = size(σxx)
    (; free_surface, nb) = b
    (η0x, η0y), (ox, oy), (nxg, nyg) = b.η0, g.offset, g.nglobal
    @hide_communication boundary_width begin
        @parallel (1:nx, 1:ny, 1:1) velocity!(
            Vx, Vy, σxx, σyy, τxy, _ρx, _ρy, ΔtV, _dx, _dy,
            free_surface, nb, η0x, η0y, ox, oy, nxg, nyg)
        ElasticWaveFD.exchange_halo!(g.backend, Vx, Vy)
    end
    return
end

@parallel_indices (ix, iy) function displacement!(U, V, Δt)
    U[ix, iy] += Δt * V[ix, iy]
    return
end

function ElasticWaveFD.step!(s::State{2, 1, <:Data.Array}, m::Material{2, 1, <:Data.Array},
        g::ElasticWaveFD.Grid{2}, Δt, ΔtV,
        b::ElasticWaveFD.BoundaryParameters = ElasticWaveFD.FREE_SLIP)
    (Ux, Uy), (Vx, Vy), (σxx, σyy), (τxy,) = s.U, s.V, s.σ, s.τ
    (; K, G) = m
    (_ρx, _ρy), (Gv,) = m._ρ, m.Gv
    _dx, _dy = 1 ./ g.d
    nx, ny = size(σxx)
    @parallel (1:nx, 1:ny) stresses!(σxx, σyy, τxy, Ux, Uy, K, G, Gv, _dx, _dy)
    velocities!(g, Vx, Vy, σxx, σyy, τxy, _ρx, _ρy, ΔtV, _dx, _dy, b)
    @parallel (1:(nx + 1), 1:ny) displacement!(Ux, Vx, Δt)
    @parallel (1:nx, 1:(ny + 1)) displacement!(Uy, Vy, Δt)
    return
end
