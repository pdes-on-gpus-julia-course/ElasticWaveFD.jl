# Included into one module per backend after its `@init_parallel_stencil`, with `ElasticWaveFD`,
# `State` and `Material` in scope: adds `step!` for fields stored as that backend's `Data.Array`.

# copies a CPU array, or every array of a `State` or `Material`, to this backend's Data.Array
to_device(A::AbstractArray) = Data.Array(A)
function to_device(s::State)
    return State((to_device(getfield(s, f)) for f in fieldnames(State))...)
end
function to_device(m::Material)
    return Material((to_device(getfield(m, f)) for f in fieldnames(Material))...)
end

@parallel_indices (ix, iy) function normal_stress!(θ, σxx, σyy, Ux, Uy, K, G, _dx, _dy)
    θ[ix, iy] = (Ux[ix + 1, iy] - Ux[ix, iy]) * _dx +
                (Uy[ix, iy + 1] - Uy[ix, iy]) * _dy
    σxx[ix, iy] = K[ix, iy] * θ[ix, iy] +
                  2 * G[ix, iy] * ((Ux[ix + 1, iy] - Ux[ix, iy]) * _dx - θ[ix, iy] / 3)
    σyy[ix, iy] = K[ix, iy] * θ[ix, iy] +
                  2 * G[ix, iy] * ((Uy[ix, iy + 1] - Uy[ix, iy]) * _dy - θ[ix, iy] / 3)
    return
end

# interior vertices: τxy stays zero on the boundary (free slip)
@parallel_indices (ix, iy) function shear_stress!(τxy, Ux, Uy, Gv, _dx, _dy)
    τxy[ix + 1, iy + 1] = Gv[ix, iy] * (
        (Ux[ix + 1, iy + 1] - Ux[ix + 1, iy]) * _dy +
        (Uy[ix + 1, iy + 1] - Uy[ix, iy + 1]) * _dx
    )
    return
end

# interior x faces
@parallel_indices (ix, iy) function velocity_x!(Vx, σxx, τxy, ρx, ΔtV, _dx, _dy)
    Vx[ix + 1, iy] += ΔtV * (
        (σxx[ix + 1, iy] - σxx[ix, iy]) * _dx +
        (τxy[ix + 1, iy + 1] - τxy[ix + 1, iy]) * _dy
    ) / ρx[ix, iy]
    return
end

# interior y faces
@parallel_indices (ix, iy) function velocity_y!(Vy, σyy, τxy, ρy, ΔtV, _dx, _dy)
    Vy[ix, iy + 1] += ΔtV * (
        (σyy[ix, iy + 1] - σyy[ix, iy]) * _dy +
        (τxy[ix + 1, iy + 1] - τxy[ix, iy + 1]) * _dx
    ) / ρy[ix, iy]
    return
end

@parallel_indices (ix, iy) function displacement!(U, V, Δt)
    U[ix, iy] += Δt * V[ix, iy]
    return
end

function ElasticWaveFD.step!(
        s::State{<:Data.Array}, m::Material{<:Data.Array}, dx, dy, Δt, ΔtV)
    (; Ux, Uy, Vx, Vy, θ, σxx, σyy, τxy) = s
    (; K, G, ρx, ρy, Gv) = m
    _dx, _dy = 1 / dx, 1 / dy
    nx, ny = size(θ)
    @parallel (1:nx, 1:ny) normal_stress!(θ, σxx, σyy, Ux, Uy, K, G, _dx, _dy)
    @parallel (1:(nx - 1), 1:(ny - 1)) shear_stress!(τxy, Ux, Uy, Gv, _dx, _dy)
    @parallel (1:(nx - 1), 1:ny) velocity_x!(Vx, σxx, τxy, ρx, ΔtV, _dx, _dy)
    @parallel (1:nx, 1:(ny - 1)) velocity_y!(Vy, σyy, τxy, ρy, ΔtV, _dx, _dy)
    @parallel (1:(nx + 1), 1:ny) displacement!(Ux, Vx, Δt)
    @parallel (1:nx, 1:(ny + 1)) displacement!(Uy, Vy, Δt)
    return
end
