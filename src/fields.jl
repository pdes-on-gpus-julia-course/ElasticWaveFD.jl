"""
    State(backend::Backend, nx, ny)

Fields of an `nx × ny` grid, zero, allocated on `backend`: displacements `Ux`, `Uy` and
velocities `Vx`, `Vy` on the domain faces, volumetric strain `θ` and normal stresses `σxx`,
`σyy` in the cell centres, shear stress `τxy` on the vertices, where it stays zero on the
boundary (free slip).
"""
struct State{A <: AbstractMatrix}
    Ux::A
    Uy::A
    Vx::A
    Vy::A
    θ::A
    σxx::A
    σyy::A
    τxy::A
end

State(d::Distributed, nx::Integer, ny::Integer) = State(d.backend, nx, ny)

"""
    Material(ρ, vp, vs)
    Material(backend::Backend, nx, ny, ρ0, vp, vs)

Elastic properties on the staggered grid from the cell-centre density `ρ` and wave speeds `vp`,
`vs`: `G = ρvs²` and `K = ρvp² - 4G/3` in the centres, `ρ` averaged arithmetically onto the
interior faces (`ρx`, `ρy`) and `G` harmonically onto the interior vertices (`Gv`).
The second constructor is for a homogeneous medium (scalar `ρ0`, `vp`, `vs`) on an `nx × ny`
grid on `backend`.
"""
struct Material{A <: AbstractMatrix}
    K::A
    G::A
    ρx::A
    ρy::A
    Gv::A
end

# Fields of a `Distributed` backend are allocated like those of the backend it wraps.
function Material(d::Distributed, nx::Integer, ny::Integer, ρ0::Real, vp::Real, vs::Real)
    return Material(d.backend, nx, ny, ρ0, vp, vs)
end

@views function Material(ρ::AbstractMatrix, vp, vs)
    G = @. ρ * vs^2
    K = @. ρ * vp^2 - 4 / 3 * ρ * vs^2
    ρx = @. 0.5 * (ρ[1:(end - 1), :] + ρ[2:end, :])
    ρy = @. 0.5 * (ρ[:, 1:(end - 1)] + ρ[:, 2:end])
    Gv = @. 4 / (
        1 / G[1:(end - 1), 1:(end - 1)] +
        1 / G[2:end, 1:(end - 1)] +
        1 / G[1:(end - 1), 2:end] +
        1 / G[2:end, 2:end]
    )
    return Material(K, G, ρx, ρy, Gv)
end
