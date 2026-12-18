"""
    Boundaries(; free_surface = false, absorbing = 0, R = 0.03)

Boundary conditions of the domain of a [`Grid`](@ref). By default, all walls
are free slip: nothing moves through a wall and there is no shear stress along it, so the waves
are reflected completely. The other options are 2D only.

- `free_surface = true`: the top wall `y = l[2]/2` is traction free (`σyy = τxy = 0`).
  It moves freely, and Rayleigh waves travel along it.
- `absorbing = n`: absorbing layers of `n` cells along the walls (except a free surface), in
  which the velocities are damped, such that the waves leave the domain instead of coming back.
- `R`: the amplitude that is left of a wave after it has crossed an absorbing layer to the wall
  and back; it sets the strength of the damping (see [`boundary_parameters`](@ref)).
"""
struct Boundaries
    free_surface::Bool
    absorbing::Int
    R::Float64
    function Boundaries(; free_surface::Bool = false, absorbing::Integer = 0, R::Real = 0.03)
        absorbing >= 0 ||
            throw(ArgumentError("absorbing = $absorbing: need a width >= 0 cells"))
        0 < R < 1 || throw(ArgumentError("R = $R: need 0 < R < 1"))
        return new(free_surface, absorbing, R)
    end
end

"""
    BoundaryParameters

What the time step needs to know about the [`Boundaries`](@ref) on this process, built by
[`boundary_parameters`](@ref): whether the top wall is a free surface, and the width `nb` (cells)
and the maximum damping rate `η0[k]` of the absorbing layers along the walls normal to axis `k`.
Where a face lies in the global domain, which the layers and the free surface depend on, the time
step takes from the [`Grid`](@ref). [`free_slip`](@ref) has neither.
"""
struct BoundaryParameters{N}
    free_surface::Bool
    nb::Int
    η0::NTuple{N, Float64}
end

"""
    free_slip(g::Grid) -> BoundaryParameters

[`BoundaryParameters`](@ref) of free-slip walls only, on a grid of the dimension of `g`: no
free surface, no absorbing layers. The default of [`step!`](@ref) and [`simulate`](@ref).
"""
free_slip(::Grid{N}) where {N} = BoundaryParameters(false, 0, ntuple(_ -> 0.0, N))

"""
    boundary_parameters(b::Boundaries, g::Grid, vpmax) -> BoundaryParameters

The [`BoundaryParameters`](@ref) of `b` on the grid `g`, for waves up to the speed `vpmax`.

In an absorbing layer, the velocity equation gets a damping term, `ρ ∂V/∂t = ∇⋅σ - ρ η V`, with
the damping rate `η = η0 (d/nb)²` at the depth `d` (cells) into a layer of `nb` cells (summed
where two layers overlap, in the corners). The quadratic profile starts gently, so that the waves
enter the layer with little reflection. A wave of speed `c` decays in space at the rate `η/2c`, so
after crossing a layer of thickness `L = nb Δx` to the wall and back it has the amplitude
`exp(-∫ η dx / c) = exp(-η0 L / 3c)` left. This is `R` for `η0 = 3 vpmax ln(1/R) / L`; slower
waves (S) are damped more. With `Δx ≠ Δy`, the layers of `nb` cells are `L = nb Δx` thick along
the left and right walls and `nb Δy` along the bottom and top, so each direction gets its own
`η0`, and all layers reach the same `R`.
"""
function boundary_parameters(b::Boundaries, g::Grid, vpmax)
    nb = b.absorbing
    length(g.n) == 3 && (b.free_surface || nb > 0) &&
        throw(ArgumentError("3D has free-slip walls only: no free surface, no absorbing layers"))
    2nb < minimum(g.nglobal) ||
        throw(ArgumentError("absorbing layers of $nb cells do not fit in $(g.nglobal) cells"))
    # rate for a layer of thickness L, which leaves the amplitude R after the way there and back
    η0(L) = nb == 0 ? 0.0 : 3 * vpmax * log(1 / b.R) / L
    return BoundaryParameters(b.free_surface, nb, map(d -> η0(nb * d), g.d))
end

# depth of a point at the distance `d` (cells) from a wall into its absorbing layer of `nb`
# cells: 0 at the inner edge (and outside the layer), 1 at the wall
@inline layer_depth(d, nb) = max(nb - d, zero(d)) / nb

"""
    damping_rate(η0x, η0y, nb, free_surface, dl, dr, db, dt)

Damping rate `η` of the absorbing layers at a point with the distances `dl`, `dr`, `db`, `dt`
(cells) from the left, right, bottom and top wall: `η0x px² + η0y py²` with the depths `px`, `py`
into the layers along x and y. A free surface on top has no layer.
"""
@inline function damping_rate(η0x, η0y, nb, free_surface, dl, dr, db, dt)
    nb == 0 && return 0.0
    px = max(layer_depth(dl, nb), layer_depth(dr, nb))
    py = free_surface ? layer_depth(db, nb) : max(layer_depth(db, nb), layer_depth(dt, nb))
    return η0x * px^2 + η0y * py^2
end
