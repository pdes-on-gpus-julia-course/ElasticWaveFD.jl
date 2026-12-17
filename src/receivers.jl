"""
    Receiver(g::Grid, x, y, nt)

Receiver at `(x, y)` recording the displacements `Ux` and `Uy` at the times `0, Δt, …, nt Δt`
of a run. The displacements are interpolated bilinearly to `(x, y)` with the stencils `rx`, `ry`
of [`receiver_stencils`](@ref) (`nothing` where another process owns them). The traces are
`NaN` until recorded.
"""
struct Receiver{SX, SY}
    x::Float64
    y::Float64
    rx::SX
    ry::SY
    Ux::Vector{Float64}
    Uy::Vector{Float64}
end

function Receiver(g::Grid, x, y, nt)
    rx, ry = receiver_stencils(g, x, y)
    return Receiver(x, y, rx, ry, fill(NaN, nt + 1), fill(NaN, nt + 1))
end

"""
    receiver_stencils(g::Grid, xr, yr) -> (rx, ry)

Stencils of the bilinear interpolation at `(xr, yr)` for `Ux` (on `v[1] × c[2]`) and `Uy`
(on `c[1] × v[2]`) of `g`, in local indices; see [`receiver_stencil`](@ref). A stencil
`(i, j)` belongs to the owner of global cell `(i, j)`; on every other process it is `nothing`.
"""
function receiver_stencils(g::Grid, xr, yr)
    (; c, v) = global_coordinates(g.nglobal, g.l)
    function local_stencil(xg, yg)
        i, j, wx, wy = receiver_stencil(xg, yg, xr, yr)
        i, j = i - g.offset[1], j - g.offset[2]
        return i in g.owned[1] && j in g.owned[2] ? (i, j, wx, wy) : nothing
    end
    return local_stencil(v[1], c[2]), local_stencil(c[1], v[2])
end

"""
    record!(r::Receiver, s::State, it)

Record the displacements of `s` at time level `it` (counted from 0) into the traces of `r`.
"""
function record!(r::Receiver, s::State, it)
    r.Ux[it + 1] = bilinear_interp(s.U[1], r.rx)
    r.Uy[it + 1] = bilinear_interp(s.U[2], r.ry)
    return r
end
