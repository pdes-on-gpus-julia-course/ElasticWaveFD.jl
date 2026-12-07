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
    Material(ρ, K, G)
    Material(backend::Backend, nx, ny, medium::Homogeneous)

Elastic properties on the staggered grid from the cell-centre arrays of density `ρ`, bulk
modulus `K` and shear modulus `G`: `K` and `G` stay in the centres, `ρ` is averaged
arithmetically onto the interior faces (`ρx`, `ρy`) and `G` harmonically onto the interior
vertices (`Gv`). The second form builds them for `medium` on an `nx × ny` grid on `backend`.
"""
struct Material{A <: AbstractMatrix}
    K::A
    G::A
    ρx::A
    ρy::A
    Gv::A
end

@views function Material(ρ::AbstractMatrix, K::AbstractMatrix, G::AbstractMatrix)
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

function Material(d::Distributed, nx::Integer, ny::Integer, medium::Homogeneous)
    return Material(d.backend, nx, ny, medium)
end
