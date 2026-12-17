"""
    Receiver(g::Grid{N}, xr::NTuple{N, Real}, nt)

Receiver at the position `xr` recording the displacement `s.U[k]` along each axis `k` at the
times `0, Δt, …, nt Δt` of a run, into the trace `U[k]`. The displacements are interpolated
multilinearly to `xr` with the `stencils` of [`receiver_stencils`](@ref) (`nothing` where
another process owns them). The traces are `NaN` until recorded.
"""
struct Receiver{N, S}
    x::NTuple{N, Float64}
    stencils::S
    U::NTuple{N, Vector{Float64}}
end

function Receiver(g::Grid{N}, xr::NTuple{N, Real}, nt) where {N}
    return Receiver(Float64.(xr), receiver_stencils(g, xr), ntuple(_ -> fill(NaN, nt + 1), N))
end

"""
    receiver_stencils(g::Grid{N}, xr) -> NTuple{N}

Stencils of the multilinear interpolation at `xr` for each displacement component `U[k]` of
`g`, which lives on the vertices `v[k]` along axis `k` and on the centres `c` along the others,
in local indices; see [`receiver_stencil`](@ref). A stencil belongs to the owner of the global
cell of its lower corner; on every other process it is `nothing`.
"""
function receiver_stencils(g::Grid{N}, xr) where {N}
    (; c, v) = global_coordinates(g.nglobal, g.l)
    return ntuple(N) do k
        i, w = receiver_stencil(ntuple(j -> j == k ? v[j] : c[j], N), xr)
        i = i .- g.offset
        all(map(in, i, g.owned)) ? (i, w) : nothing
    end
end

"""
    record!(r::Receiver, s::State, it)

Record the displacements of `s` at time level `it` (counted from 0) into the traces of `r`.
"""
function record!(r::Receiver, s::State, it)
    foreach((A, U, st) -> U[it + 1] = multilinear_interp(A, st), s.U, r.U, r.stencils)
    return r
end
