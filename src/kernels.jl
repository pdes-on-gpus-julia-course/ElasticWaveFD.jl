# Included into one module per backend after its `@init_parallel_stencil`, with `ElasticWaveFD`,
# `State` and `Material` in scope: adds `step!` for fields stored as that backend's `Data.Array`.
# The kernels take the fields as the tuples over the axes that `State` and `Material` store and
# dispatch on their lengths.

@parallel_indices (ix, iy) function stresses!(
        σ::NTuple{2}, τ::NTuple{1}, U::NTuple{2}, K, G, Gv::NTuple{1}, _d)
    (σxx, σyy), (τxy,), (Ux, Uy), (Gxy,), (_dx, _dy) = σ, τ, U, Gv, _d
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
        τxy[ix + 1, iy + 1] = Gxy[ix, iy] * (
            (Ux[ix + 1, iy + 1] - Ux[ix + 1, iy]) * _dy +
            (Uy[ix + 1, iy + 1] - Uy[ix, iy + 1]) * _dx
        )
    end
    return
end

@parallel_indices (ix, iy, iz) function stresses!(
        σ::NTuple{3}, τ::NTuple{3}, U::NTuple{3}, K, G, Gv::NTuple{3}, _d)
    (σxx, σyy, σzz), (τxy, τxz, τyz), (Ux, Uy, Uz) = σ, τ, U
    (Gxy, Gxz, Gyz), (_dx, _dy, _dz) = Gv, _d
    nx, ny, nz = size(σxx)
    if ix <= nx && iy <= ny && iz <= nz
        εxx = (Ux[ix + 1, iy, iz] - Ux[ix, iy, iz]) * _dx
        εyy = (Uy[ix, iy + 1, iz] - Uy[ix, iy, iz]) * _dy
        εzz = (Uz[ix, iy, iz + 1] - Uz[ix, iy, iz]) * _dz
        θ = εxx + εyy + εzz
        λ = K[ix, iy, iz] - 2 * G[ix, iy, iz] / 3
        σxx[ix, iy, iz] = λ * θ + 2 * G[ix, iy, iz] * εxx
        σyy[ix, iy, iz] = λ * θ + 2 * G[ix, iy, iz] * εyy
        σzz[ix, iy, iz] = λ * θ + 2 * G[ix, iy, iz] * εzz
    end
    # interior edges; τ stays zero on the walls
    if ix < nx && iy < ny && iz <= nz
        τxy[ix + 1, iy + 1, iz] = Gxy[ix, iy, iz] * (
            (Ux[ix + 1, iy + 1, iz] - Ux[ix + 1, iy, iz]) * _dy +
            (Uy[ix + 1, iy + 1, iz] - Uy[ix, iy + 1, iz]) * _dx
        )
    end
    if ix < nx && iy <= ny && iz < nz
        τxz[ix + 1, iy, iz + 1] = Gxz[ix, iy, iz] * (
            (Ux[ix + 1, iy, iz + 1] - Ux[ix + 1, iy, iz]) * _dz +
            (Uz[ix + 1, iy, iz + 1] - Uz[ix, iy, iz + 1]) * _dx
        )
    end
    if ix <= nx && iy < ny && iz < nz
        τyz[ix, iy + 1, iz + 1] = Gyz[ix, iy, iz] * (
            (Uy[ix, iy + 1, iz + 1] - Uy[ix, iy + 1, iz]) * _dz +
            (Uz[ix, iy + 1, iz + 1] - Uz[ix, iy, iz + 1]) * _dy
        )
    end
    return
end

# interior x and y faces; in the absorbing layers, the velocities are damped with the rate η
# (implicitly, V_new = (V + ΔtV a) / (1 + η ΔtV)). The global position of a face, for the layers
# and the free surface, is the local index plus the offset `o` of the local grid in the global
# one of `ng` cells.
@parallel_indices (ix, iy) function velocity!(
        V::NTuple{2}, σ::NTuple{2}, τ::NTuple{1}, _ρ::NTuple{2}, ΔtV, _d,
        free_surface, nb, η0, o, ng)
    (Vx, Vy), (σxx, σyy), (τxy,), (_ρx, _ρy), (_dx, _dy) = V, σ, τ, _ρ, _d
    nx, ny = size(σxx)
    if ix < nx
        η = ElasticWaveFD.face_damping(η0, nb, free_surface, 1, (ix + 1, iy), o, ng)
        Vx[ix + 1, iy] = (Vx[ix + 1, iy] +
                          ΔtV *
                          (
                              (σxx[ix + 1, iy] - σxx[ix, iy]) * _dx +
                              (τxy[ix + 1, iy + 1] - τxy[ix + 1, iy]) * _dy
                          ) * _ρx[ix, iy]) / (1 + η * ΔtV)
    end
    if iy < ny
        η = ElasticWaveFD.face_damping(η0, nb, free_surface, 2, (ix, iy + 1), o, ng)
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
    if free_surface && iy == ny && o[2] + ny == ng[2]
        η = ElasticWaveFD.face_damping(η0, nb, free_surface, 2, (ix, ny + 1), o, ng)
        Vy[ix, ny + 1] = (Vy[ix, ny + 1] -
                          ΔtV * 2 * σyy[ix, ny] * _dy * _ρy[ix, ny - 1]) / (1 + η * ΔtV)
    end
    return
end

@parallel_indices (ix, iy, iz) function velocity!(
        V::NTuple{3}, σ::NTuple{3}, τ::NTuple{3}, _ρ::NTuple{3}, ΔtV, _d,
        free_surface, nb, η0, o, ng)
    (Vx, Vy, Vz), (σxx, σyy, σzz), (τxy, τxz, τyz) = V, σ, τ
    (_ρx, _ρy, _ρz), (_dx, _dy, _dz) = _ρ, _d
    nx, ny, nz = size(σxx)
    # interior faces; the wall-normal velocities stay zero (free slip)
    if ix < nx && iy <= ny && iz <= nz
        η = ElasticWaveFD.face_damping(η0, nb, free_surface, 1, (ix + 1, iy, iz), o, ng)
        Vx[ix + 1, iy, iz] = (Vx[ix + 1, iy, iz] +
                              ΔtV *
                              (
                                  (σxx[ix + 1, iy, iz] - σxx[ix, iy, iz]) * _dx +
                                  (τxy[ix + 1, iy + 1, iz] - τxy[ix + 1, iy, iz]) * _dy +
                                  (τxz[ix + 1, iy, iz + 1] - τxz[ix + 1, iy, iz]) * _dz
                              ) * _ρx[ix, iy, iz]) / (1 + η * ΔtV)
    end
    if ix <= nx && iy < ny && iz <= nz
        η = ElasticWaveFD.face_damping(η0, nb, free_surface, 2, (ix, iy + 1, iz), o, ng)
        Vy[ix, iy + 1, iz] = (Vy[ix, iy + 1, iz] +
                              ΔtV *
                              (
                                  (σyy[ix, iy + 1, iz] - σyy[ix, iy, iz]) * _dy +
                                  (τxy[ix + 1, iy + 1, iz] - τxy[ix, iy + 1, iz]) * _dx +
                                  (τyz[ix, iy + 1, iz + 1] - τyz[ix, iy + 1, iz]) * _dz
                              ) * _ρy[ix, iy, iz]) / (1 + η * ΔtV)
    end
    if ix <= nx && iy <= ny && iz < nz
        η = ElasticWaveFD.face_damping(η0, nb, free_surface, 3, (ix, iy, iz + 1), o, ng)
        Vz[ix, iy, iz + 1] = (Vz[ix, iy, iz + 1] +
                              ΔtV *
                              (
                                  (σzz[ix, iy, iz + 1] - σzz[ix, iy, iz]) * _dz +
                                  (τxz[ix + 1, iy, iz + 1] - τxz[ix, iy, iz + 1]) * _dx +
                                  (τyz[ix, iy + 1, iz + 1] - τyz[ix, iy, iz + 1]) * _dy
                              ) * _ρz[ix, iy, iz]) / (1 + η * ΔtV)
    end
    # free surface on top (z): as in 2D, σzz is mirrored and τxz = τyz = 0 on the top edges,
    # so ∂σzz/∂z = -2σzz[ix, iy, nz]/Δz
    if free_surface && ix <= nx && iy <= ny && iz == nz && o[3] + nz == ng[3]
        η = ElasticWaveFD.face_damping(η0, nb, free_surface, 3, (ix, iy, nz + 1), o, ng)
        Vz[ix, iy, nz + 1] = (Vz[ix, iy, nz + 1] -
                              ΔtV * 2 * σzz[ix, iy, nz] * _dz * _ρz[ix, iy, nz - 1]) /
                             (1 + η * ΔtV)
    end
    return
end

function velocities!(g::ElasticWaveFD.Grid, V, σ, τ, _ρ, ΔtV, _d, b)
    @parallel map(n -> 1:n, g.n) velocity!(
        V, σ, τ, _ρ, ΔtV, _d, b.free_surface, b.nb, b.η0, g.offset, g.nglobal)
    return
end

function velocities!(
        g::ElasticWaveFD.Grid{N, <:ElasticWaveFD.Distributed}, V, σ, τ, _ρ, ΔtV, _d, b
) where {N}
    boundary_width = ElasticWaveFD.boundary_width(g.backend, N)
    # Interior update followed by halo exchange, i.e., no communication hiding
    if isnothing(boundary_width)
        # The interior update from the non-distributed method above
        @invoke velocities!(g::ElasticWaveFD.Grid, V, σ, τ, _ρ, ΔtV, _d, b)
        ElasticWaveFD.exchange_halo!(g.backend, V...)
        return
    end
    # Overlap the interior update with the halo exchange, i.e., communication hiding
    @hide_communication boundary_width begin
        @parallel (map(n -> 1:n, g.n)..., ntuple(_ -> 1:1, 3 - N)...) velocity!(
            V, σ, τ, _ρ, ΔtV, _d, b.free_surface, b.nb, b.η0, g.offset, g.nglobal)
        ElasticWaveFD.exchange_halo!(g.backend, V...)
    end
    return
end

@parallel_indices (ix, iy) function displacement!(U, V, Δt)
    U[ix, iy] += Δt * V[ix, iy]
    return
end

@parallel_indices (ix, iy, iz) function displacement!(
        U::Data.Array{3}, V::Data.Array{3}, Δt)
    U[ix, iy, iz] += Δt * V[ix, iy, iz]
    return
end

function ElasticWaveFD.step!(s::State{N, <:Any, <:Data.Array},
        m::Material{N, <:Any, <:Data.Array}, g::ElasticWaveFD.Grid{N}, Δt, ΔtV,
        b::ElasticWaveFD.BoundaryParameters{N} = ElasticWaveFD.free_slip(g)) where {N}
    _d = 1 ./ g.d
    @parallel map(n -> 1:n, g.n) stresses!(s.σ, s.τ, s.U, m.K, m.G, m.Gv, _d)
    velocities!(g, s.V, s.σ, s.τ, m._ρ, ΔtV, _d, b)
    for (Uk, Vk) in zip(s.U, s.V)
        @parallel displacement!(Uk, Vk, Δt)
    end
    return
end
