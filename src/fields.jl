"""
    shear_axes(::Val{N})

The axis pairs `(i, j)`, `i < j`, that carry a shear stress: `((1, 2),)` (τxy) in 2D,
`((1, 2), (1, 3), (2, 3))` (τxy, τxz, τyz) in 3D.
"""
shear_axes(::Val{N}) where {N} = Tuple((i, j) for j in 2:N for i in 1:(j - 1))

"""
    State(backend::Backend, n::NTuple{N, Integer})

Fields of a grid with `n` cells, zero, allocated on `backend`: displacements `U[k]` and
velocities `V[k]` on the faces normal to axis `k`, normal stresses `σ[k]` in the cell
centres, shear stresses `τ[m]` on the edges of the `m`-th axis pair in `shear_axes`, where
they stay zero on the boundary (free slip). The volumetric strain `θ` is not stored, but
computed on the fly from the displacements.
"""
struct State{N, M, A <: AbstractArray{<:Any, N}}
    U::NTuple{N, A}
    V::NTuple{N, A}
    σ::NTuple{N, A}
    τ::NTuple{M, A}
end

State(d::Distributed, n::NTuple{N, Integer}) where {N} = State(d.backend, n)

"""
    Material(ρ, K, G)
    Material(backend::Backend, n::NTuple{N, Integer}, medium::Homogeneous)

Elastic properties on the staggered grid from the cell-centre arrays of density `ρ`, bulk
modulus `K` and shear modulus `G`: `K` and `G` stay in the centres, `ρ` is averaged
arithmetically onto the interior faces normal to axis `k` and stored inverted (`_ρ[k]` =
1/ρ), and `G` harmonically onto the interior edges of the `m`-th axis pair in `shear_axes`
(`Gv[m]`). The second constructor builds them for `medium` on a grid with `n` cells on
`backend`.
"""
struct Material{N, M, A <: AbstractArray{<:Any, N}}
    K::A
    G::A
    _ρ::NTuple{N, A}
    Gv::NTuple{M, A}
end

function Material(ρ::AbstractArray{<:Any, N}, K::AbstractArray{<:Any, N},
        G::AbstractArray{<:Any, N}) where {N}
    # arithmetic mean of the two cells either side of each face
    _ρ = ntuple(k -> 2 ./ (lo(ρ, k) .+ hi(ρ, k)), N)
    # harmonic mean of the four cells around each edge of axes i and j
    _G = 1 ./ G
    Gv = map(shear_axes(Val(N))) do (i, j)
        4 ./ (lo(lo(_G, i), j) .+ hi(lo(_G, i), j) .+
              lo(hi(_G, i), j) .+ hi(hi(_G, i), j))
    end
    return Material(K, G, _ρ, Gv)
end

function Material(d::Distributed, n::NTuple{N, Integer}, medium::Homogeneous) where {N}
    return Material(d.backend, n, medium)
end
