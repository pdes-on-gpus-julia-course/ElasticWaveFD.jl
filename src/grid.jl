"""
    Grid(backend::Backend, nx, ny = nx; lx = 8.0, ly = lx)

Staggered grid of the domain `[-lx/2, lx/2] × [-ly/2, ly/2]`. For fields on `backend`:
one has `n = (nx, ny)` local cells with centres `xc × yc` and vertices `xv × yv`, and the
cell size `dx × dy` of all `nglobal` cells. The local index `i` corresponds to the global
index `offset[d] + i` along dimension `d`. `owned[d]` are the local cells this process
owns, such that every global cell has exactly one owner. With a [`Distributed`](@ref)
backend, `nx × ny` are the local sizes of the active ImplicitGlobalGrid grid; otherwise
the local grid is equal to the global one.
"""
struct Grid{B <: Backend, R <: AbstractRange{Float64}}
    backend::B
    n::NTuple{2, Int}
    nglobal::NTuple{2, Int}
    offset::NTuple{2, Int}
    owned::NTuple{2, UnitRange{Int}}
    lx::Float64
    ly::Float64
    dx::Float64
    dy::Float64
    xc::R
    yc::R
    xv::R
    yv::R
end

function Grid(backend::Backend, nx::Integer, ny::Integer = nx; lx::Real = 8.0,
        ly::Real = lx)
    (; offset, nglobal, owned) = partition(backend, nx, ny)
    (; dx, dy, xc, yc, xv, yv) = global_coordinates(nglobal, lx, ly)
    ix, iy = offset[1] .+ (1:nx), offset[2] .+ (1:ny)
    return Grid(
        backend, (nx, ny), nglobal, offset, owned, Float64(lx), Float64(ly), dx, dy,
        xc[ix], yc[iy], xv[ix[1]:(ix[end] + 1)], yv[iy[1]:(iy[end] + 1)])
end

# cell size and the centre and vertex coordinates of the global grid
function global_coordinates((nxg, nyg), lx, ly)
    dx, dy = lx / nxg, ly / nyg
    xc = LinRange(-lx/2+dx/2, lx/2-dx/2, nxg)
    yc = LinRange(-ly/2+dy/2, ly/2-dy/2, nyg)
    xv = LinRange(-lx/2, lx/2, nxg+1)
    yv = LinRange(-ly/2, ly/2, nyg+1)
    return (; dx, dy, xc, yc, xv, yv)
end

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
    receiver_stencils(g::Grid, xr, yr) -> (rx, ry)

Stencils of the bilinear interpolation at `(xr, yr)` for `Ux` (on `xv × yc`) and `Uy` (on
`xc × yv`), in local indices; see [`receiver_stencil`](@ref). A stencil `(i, j)` belongs to the
owner of global cell `(i, j)`; on every other process it is `nothing`.
"""
function receiver_stencils(g::Grid, xr, yr)
    (; xc, yc, xv, yv) = global_coordinates(g.nglobal, g.lx, g.ly)
    function local_stencil(xg, yg)
        i, j, wx, wy = receiver_stencil(xg, yg, xr, yr)
        i, j = i - g.offset[1], j - g.offset[2]
        return i in g.owned[1] && j in g.owned[2] ? (i, j, wx, wy) : nothing
    end
    return local_stencil(xv, yc), local_stencil(xc, yv)
end
