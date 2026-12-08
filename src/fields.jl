"""
    State(backend::Backend, nx, ny)

Fields of an `nx × ny` grid, zero, allocated on `backend`: displacements `Ux`, `Uy` and
velocities `Vx`, `Vy` on the domain faces, normal stresses `σxx`, `σyy` in the cell centres,
shear stress `τxy` on the vertices, where it stays zero on the boundary (free slip). The
volumetric strain `θ` is not stored, but computed on the fly from the displacements.
"""
struct State{A <: AbstractMatrix}
    Ux::A
    Uy::A
    Vx::A
    Vy::A
    σxx::A
    σyy::A
    τxy::A
end

State(d::Distributed, nx::Integer, ny::Integer) = State(d.backend, nx, ny)

"""
    Material(ρ, K, G)
    Material(g::Grid, medium)
    Material(backend::Backend, nx, ny, medium::Homogeneous)

Elastic properties on the staggered grid from the cell-centre arrays of density `ρ`, bulk
modulus `K` and shear modulus `G`: `K` and `G` stay in the centres, `ρ` is averaged
arithmetically onto the interior faces and stored inverted (`_ρx`, `_ρy` = 1/ρ) and `G`
harmonically onto the interior vertices (`Gv`). The second constructor builds them via
the evaluation of `medium(x, y) -> (; ρ, K, G)` at the cell centres of `g`, on its 
backend. The third constructor fills an `nx × ny` grid on `backend` with a homogeneous
`medium`. On a GPU, `medium` runs in a kernel: it must not throw nor read non-constant
globals.
"""
struct Material{A <: AbstractMatrix}
    K::A
    G::A
    _ρx::A
    _ρy::A
    Gv::A
end

@views function Material(ρ::AbstractMatrix, K::AbstractMatrix, G::AbstractMatrix)
    _ρx = @. 1.0 / (0.5 * (ρ[1:(end - 1), :] + ρ[2:end, :]))
    _ρy = @. 1.0 / (0.5 * (ρ[:, 1:(end - 1)] + ρ[:, 2:end]))
    Gv = @. 4 / (
        1 / G[1:(end - 1), 1:(end - 1)] +
        1 / G[2:end, 1:(end - 1)] +
        1 / G[1:(end - 1), 2:end] +
        1 / G[2:end, 2:end]
    )
    return Material(K, G, _ρx, _ρy, Gv)
end

function Material(d::Distributed, nx::Integer, ny::Integer, medium::Homogeneous)
    return Material(d.backend, nx, ny, medium)
end
