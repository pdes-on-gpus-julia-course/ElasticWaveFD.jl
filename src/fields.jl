"""
    State(g::Grid)

Fields of the local grid of `g`, zero, allocated on its backend: displacements `Ux`, `Uy` and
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

State(g::Grid) = State(g.backend, g.n...)
State(d::Distributed, nx::Integer, ny::Integer) = State(d.backend, nx, ny)

"""
    set_initial!(s::State, g::Grid, U0)

Set the displacements of `s` to `U0(x, y) -> (Ux, Uy)` at their faces of `g`: `Ux` on
`xv × yc`, `Uy` on `xc × yv`. Evaluated on the backend of `s`.
"""
function set_initial!(s::State, g::Grid, U0)
    s.Ux .= first.(U0.(g.xv, g.yc'))
    s.Uy .= last.(U0.(g.xc, g.yv'))
    return s
end

"""
    Material(ρ, K, G)
    Material(g::Grid, medium::Homogeneous)

Elastic properties on the staggered grid from the cell-centre arrays of density `ρ`, bulk
modulus `K` and shear modulus `G`: `K` and `G` stay in the centres, `ρ` is averaged
arithmetically onto the interior faces and stored inverted (`_ρx`, `_ρy` = 1/ρ) and `G`
harmonically onto the interior vertices (`Gv`). The second constructor builds them for
`medium` on the local grid of `g`, on its backend.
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

Material(g::Grid, medium::Homogeneous) = Material(g.backend, g.n..., medium)

function Material(d::Distributed, nx::Integer, ny::Integer, medium::Homogeneous)
    return Material(d.backend, nx, ny, medium)
end
