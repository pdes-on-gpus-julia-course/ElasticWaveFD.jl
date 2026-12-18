"""
    shear_axes(::Val{N})

The axis pairs `(i, j)`, `i < j`, that carry a shear stress: `((1, 2),)` (τxy) in 2D,
`((1, 2), (1, 3), (2, 3))` (τxy, τxz, τyz) in 3D.
"""
shear_axes(::Val{N}) where {N} = Tuple((i, j) for j in 2:N for i in 1:(j - 1))

"""
    State(g::Grid)

Fields of the local grid of `g`, zero, allocated on its backend: displacements `U[k]` and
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

State(g::Grid) = State(g.backend, g.n)
State(d::Distributed, n::NTuple{N, Integer}) where {N} = State(d.backend, n)

Adapt.@adapt_structure State

"""
    set_initial!(s::State{N}, g::Grid{N}, U0)

Set the displacements of `s` to `U0(x...) -> U` (an `N`-tuple) at their faces of `g`: `U[k]`
on the vertices `v[k]` along axis `k` and on the centres `c` along the others. Evaluated on
the backend of `s`.
"""
function set_initial!(s::State{N}, g::Grid{N}, U0) where {N}
    # coordinates `x` along axis `k`, as an array that broadcasts along that axis
    along(x, k) = reshape(x, ntuple(j -> j == k ? length(x) : 1, N))
    for k in 1:N
        x = ntuple(j -> along(j == k ? g.v[j] : g.c[j], j), N)
        s.U[k] .= getindex.(U0.(x...), k)
    end
    return s
end

"""
    Material(ρ, K, G)
    Material(g::Grid, medium)

Elastic properties on the staggered grid from the cell-centre arrays of density `ρ`, bulk
modulus `K` and shear modulus `G`: `K` and `G` stay in the centres, `ρ` is averaged
arithmetically onto the interior faces normal to axis `k` and stored inverted (`_ρ[k]` =
1/ρ), and `G` harmonically onto the interior edges of the `m`-th axis pair in `shear_axes`
(`Gv[m]`). The second constructor builds them on the local grid of `g`, on its backend, from
`medium(x...) -> (; ρ, K, G)`, the properties at the point `x`; it is evaluated on the CPU at
the cell centres, so it may be any Julia function, and a [`Homogeneous`](@ref) medium is one.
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

Material(g::Grid, medium::Homogeneous) = Material(g.backend, g.n, medium)

function Material(g::Grid, medium)
    # evaluate medium at every cell center x
    p = map(x -> medium(x...), Iterators.product(g.c...))
    # three arrays to the backend, averaged onto the faces and edges there
    on_backend(f) = adapt(g.backend, map(q -> Float64(getfield(q, f)), p))
    return Material(on_backend(:ρ), on_backend(:K), on_backend(:G))
end

function Material(d::Distributed, n::NTuple{N, Integer}, medium::Homogeneous) where {N}
    return Material(d.backend, n, medium)
end

Adapt.@adapt_structure Material
