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

function Material(g::Grid, medium)
    # an array of the cell centres on the backend, to allocate ρ, K and G like it
    A = Material(g.backend, g.n..., Homogeneous(1.0, 1.0, 1.0)).K
    ρ, K, G = similar(A), similar(A), similar(A)
    ρ .= ((x, y) -> medium(x, y).ρ).(g.xc, g.yc')
    K .= ((x, y) -> medium(x, y).K).(g.xc, g.yc')
    G .= ((x, y) -> medium(x, y).G).(g.xc, g.yc')
    return Material(ρ, K, G)
end

"""
    stable_time_step_size(g::Grid, vpmax, ttot; safety = 1.1) -> (Δt, nt)

Time step within the CFL limit of the staggered grid for the P-wave velocity `vpmax`, divided by
`safety ≥ 1` (else an `ArgumentError`) and shortened so that `nt` equal steps reach `ttot` exactly.
"""
function stable_time_step_size(g::Grid, vpmax, ttot; safety = 1.1)
    safety >= 1 || throw(ArgumentError("need safety ≥ 1; got safety = $safety"))
    Δt = 1 / (vpmax * sqrt(1 / g.dx^2 + 1 / g.dy^2)) / safety
    nt = ceil(Int, ttot / Δt)
    return ttot / nt, nt
end
