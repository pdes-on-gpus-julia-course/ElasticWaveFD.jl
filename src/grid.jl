"""
    Grid(backend::Backend, n::NTuple{N, Integer}; l::NTuple{N, Real} = (8.0, …))

Staggered grid of `n` local cells for fields on `backend`, on the domain
`[-l[1]/2, l[1]/2] × … × [-l[N]/2, l[N]/2]`, with `n > 0` and `l > 0` (else an
`ArgumentError`). Along axis `k`, the local cells have the centres `c[k]` and the vertices
`v[k]`, and all `nglobal[k]` cells have the size `d[k]`. The local index `i` corresponds to
the global index `offset[k] + i`, and `owned[k]` are the local cells this process owns,
such that every global cell has exactly one owner. With a [`Distributed`](@ref) backend,
`n` are the local sizes of the active ImplicitGlobalGrid grid; otherwise the local grid is
equal to the global one.
"""
struct Grid{N, B <: Backend, R <: AbstractRange{Float64}}
    backend::B
    n::NTuple{N, Int}
    nglobal::NTuple{N, Int}
    offset::NTuple{N, Int}
    owned::NTuple{N, UnitRange{Int}}
    l::NTuple{N, Float64}
    d::NTuple{N, Float64}
    c::NTuple{N, R}
    v::NTuple{N, R}
end

function Grid(backend::Backend, n::NTuple{N, Integer};
        l::NTuple{N, Real} = ntuple(_ -> 8.0, N)) where {N}
    n = Int.(n)
    all(>(0), n) || throw(ArgumentError("need n > 0 along every axis; got n = $n"))
    l = Float64.(l)
    all(>(0), l) || throw(ArgumentError("need l > 0 along every axis; got l = $l"))

    (; offset, nglobal, owned) = partition(backend, n)
    (; d, c, v) = global_coordinates(nglobal, l)
    i = map((o, n) -> o .+ (1:n), offset, n)
    return Grid(backend, n, nglobal, offset, owned, l, d,
        map(getindex, c, i), map((v, i) -> v[first(i):(last(i) + 1)], v, i))
end

# cell size and the centre and vertex coordinates of the global grid
function global_coordinates(n::NTuple{N, Int}, l::NTuple{N, Float64}) where {N}
    d = l ./ n
    c = map((l, d, n) -> LinRange(-l/2+d/2, l/2-d/2, n), l, d, n)
    v = map((l, n) -> LinRange(-l/2, l/2, n+1), l, n)
    return (; d, c, v)
end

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
    stable_time_step_size(g::Grid, vpmax, ttot; safety = 1.1) -> (Δt, nt)

Time step within the CFL limit of the staggered grid for the P-wave velocity `vpmax`, divided by
`safety ≥ 1` (else an `ArgumentError`) and shortened so that `nt` equal steps reach `ttot` exactly.
"""
function stable_time_step_size(g::Grid, vpmax, ttot; safety = 1.1)
    safety >= 1 || throw(ArgumentError("need safety ≥ 1; got safety = $safety"))
    Δt = 1 / (vpmax * sqrt(sum(1 ./ g.d .^ 2))) / safety
    nt = ceil(Int, ttot / Δt)
    return ttot / nt, nt
end
