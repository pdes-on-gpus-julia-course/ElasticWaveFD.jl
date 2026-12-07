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

"""
    Material(ρ, vp, vs)
    Material(backend::Backend, nx, ny, ρ0, vp, vs)

Elastic properties on the staggered grid from the cell-centre density `ρ` and wave speeds `vp`,
`vs`: `G = ρvs²` and `K = ρvp² - 4G/3` in the centres, `ρ` averaged arithmetically onto the
interior faces and stored inverted (`_ρx`, `_ρy` = 1/ρ) and `G` harmonically onto the interior 
vertices (`Gv`). The second constructor is for a homogeneous medium (scalar `ρ0`, `vp`, `vs`) 
on an `nx × ny` grid on `backend`.
"""
struct Material{A <: AbstractMatrix}
    K::A
    G::A
    _ρx::A
    _ρy::A
    Gv::A
end

@views function Material(ρ::AbstractMatrix, vp, vs)
    G = @. ρ * vs^2
    K = @. ρ * vp^2 - 4 / 3 * ρ * vs^2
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
